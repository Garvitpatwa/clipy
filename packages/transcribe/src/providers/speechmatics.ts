/**
 * Speechmatics batch `/v2/jobs`: upload the audio with a job config, poll the
 * job until it is done, then read the json-v2 transcript, which has a time for
 * every word and punctuation mark (seconds).
 */
import { z } from "zod";
import { readFile } from "node:fs/promises";
import { joinUrl, ProviderError, requestJson, sleep } from "./http.js";
import { groupWordsIntoSegments, toTimeline, type TimedWord } from "../chunking.js";
import type { AudioInput, EngineOutput } from "./common.js";

/** The EU endpoint. Jobs stay in the region they were sent to; `us1` and `au1` serve the same API. */
export const SPEECHMATICS_BASE_URL = "https://eu1.asr.api.speechmatics.com";
/** The most accurate batch model; `standard` is faster and cheaper. */
export const SPEECHMATICS_DEFAULT_MODEL = "enhanced";
/** Uploaded files must be smaller than 1 GB, about 8.6 hours of the 16 kHz mono WAV. */
export const SPEECHMATICS_MAX_UPLOAD_BYTES = 1_000_000_000;

const Created = z.object({ id: z.string().min(1) }).passthrough();
const Job = z.object({ job: z.object({ status: z.string() }).passthrough() }).passthrough();

const Alternative = z.object({ content: z.string(), language: z.string().optional() }).passthrough();
const TimedItem = z
  .object({
    type: z.enum(["word", "punctuation"]),
    start_time: z.number(),
    end_time: z.number(),
    attaches_to: z.string().optional(),
    alternatives: z.array(Alternative).optional(),
  })
  .passthrough();
export type SpeechmaticsItem = z.infer<typeof TimedItem>;

const Transcript = z
  .object({
    metadata: z
      .object({
        transcription_config: z.object({ language: z.string().optional() }).passthrough().optional(),
        language_pack_info: z.object({ word_delimiter: z.string().optional() }).passthrough().optional(),
      })
      .passthrough()
      .optional(),
    // Other item types (entities, and any added later) are skipped, as the API docs ask.
    results: z.array(z.object({ type: z.string() }).passthrough()),
  })
  .passthrough();

export interface SpeechmaticsLimits {
  pollIntervalMs?: number;
  /** Give up after this long; long recordings take a while to process. */
  timeoutMs?: number;
  maxUploadBytes?: number;
}

/**
 * The job config. The language is detected; `allow` keeps a short clip, where
 * detection is less sure, from being rejected, and `default_language` keeps a
 * recording with no speech from being rejected (it comes back with no words).
 */
function jobConfig(model: string) {
  return {
    type: "transcription",
    transcription_config: { language: "auto", model },
    language_identification_config: { low_confidence_action: "allow", default_language: "en" },
  };
}

/**
 * Words with punctuation joined on. Each punctuation mark says which side it
 * attaches to: `previous` (a full stop), `next` (an opening quote), `both` (a
 * hyphen joins the words either side) or `none` (stands alone).
 */
export function speechmaticsWords(items: SpeechmaticsItem[]): TimedWord[] {
  const words: TimedWord[] = [];
  let prefix = "";
  let glueNext = false;
  for (const item of items) {
    const text = item.alternatives?.[0]?.content ?? "";
    if (!text) continue;
    const prev = words[words.length - 1];
    if (item.type === "punctuation") {
      const side = item.attaches_to ?? "previous";
      if ((side === "previous" || side === "both") && prev) {
        prev.text += text;
        prev.end = Math.max(prev.end, item.end_time);
        glueNext = side === "both";
      } else if (side === "next" || side === "both") {
        prefix += text;
      } else {
        words.push({ start: item.start_time, end: item.end_time, text });
      }
      continue;
    }
    if (glueNext && prev) {
      prev.text += prefix + text;
      prev.end = Math.max(prev.end, item.end_time);
    } else {
      words.push({ start: item.start_time, end: item.end_time, text: prefix + text });
    }
    prefix = "";
    glueNext = false;
  }
  if (prefix) {
    const last = words[words.length - 1];
    if (last) last.text += prefix;
  }
  return words;
}

export async function transcribeSpeechmatics(
  input: AudioInput,
  config: { apiKey: string; model?: string; baseUrl?: string },
  limits: SpeechmaticsLimits = {},
): Promise<EngineOutput> {
  const provider = "speechmatics";
  const base = config.baseUrl || SPEECHMATICS_BASE_URL;
  const model = config.model || SPEECHMATICS_DEFAULT_MODEL;
  const auth = { Authorization: `Bearer ${config.apiKey}` };
  const pollMs = limits.pollIntervalMs ?? 3000;
  const timeoutMs = limits.timeoutMs ?? 60 * 60 * 1000;

  // Checked before anything is sent: the provider would only reject the job after the whole upload.
  if (input.info.dataOffset + input.info.dataBytes >= (limits.maxUploadBytes ?? SPEECHMATICS_MAX_UPLOAD_BYTES)) {
    throw new ProviderError(provider, undefined, "the audio is over the provider's 1 GB upload limit");
  }
  const audio = await readFile(input.wavPath);
  const form = new FormData();
  form.append("config", JSON.stringify(jobConfig(model)));
  form.append("data_file", new Blob([new Uint8Array(audio)], { type: "audio/wav" }), "audio.wav");
  const created = Created.safeParse(
    await requestJson(provider, joinUrl(base, "v2/jobs"), { method: "POST", headers: auth, body: form }, input.signal),
  );
  if (!created.success) throw new ProviderError(provider, 201, "unexpected answer shape");
  input.onProgress?.(0.2);

  const jobUrl = joinUrl(base, `v2/jobs/${encodeURIComponent(created.data.id)}`);
  const started = Date.now();
  for (;;) {
    await sleep(pollMs, input.signal);
    const polled = Job.safeParse(await requestJson(provider, jobUrl, { headers: auth }, input.signal));
    if (!polled.success) throw new ProviderError(provider, 200, "unexpected answer shape");
    const { status } = polled.data.job;
    if (status === "done") break;
    // The job's own error list is not used: it is the provider's text, not ours to show.
    if (status === "rejected") throw new ProviderError(provider, undefined, "the provider rejected this audio");
    if (status === "deleted" || status === "expired") {
      throw new ProviderError(provider, undefined, "the job was removed before the transcript was ready");
    }
    if (Date.now() - started > timeoutMs) throw new ProviderError(provider, undefined, "timed out waiting for the transcript");
    input.onProgress?.(Math.min(0.95, 0.2 + (Date.now() - started) / Math.max(60_000, input.info.durationSec * 300)));
  }

  const parsed = Transcript.safeParse(
    await requestJson(provider, `${jobUrl}/transcript?format=json-v2`, { headers: auth }, input.signal),
  );
  if (!parsed.success) throw new ProviderError(provider, 200, "unexpected answer shape");
  const items: SpeechmaticsItem[] = [];
  for (const raw of parsed.data.results) {
    if (raw.type !== "word" && raw.type !== "punctuation") continue;
    const item = TimedItem.safeParse(raw);
    if (!item.success) throw new ProviderError(provider, 200, "unexpected answer shape");
    items.push(item.data);
  }

  const meta = parsed.data.metadata;
  const delimiter = meta?.language_pack_info?.word_delimiter ?? " ";
  // With "auto", the job's language is "auto"; the language used is on each word.
  const jobLanguage = meta?.transcription_config?.language;
  const language = items.find((i) => i.type === "word")?.alternatives?.[0]?.language ?? (jobLanguage !== "auto" ? jobLanguage : undefined);
  input.onProgress?.(1);
  return {
    segments: toTimeline(groupWordsIntoSegments(speechmaticsWords(items), delimiter)),
    language,
    engine: `speechmatics:${model}`,
    gaps: [],
  };
}
