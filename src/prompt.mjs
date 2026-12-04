import { createHash } from "node:crypto";
import { existsSync, mkdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { homedir } from "node:os";
import { extname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { appHome } from "./config.mjs";
import { formatToolInstructions, normalizeToolsSpec } from "./tools.mjs";

export const COMPACTION_PREFIX = "antigravity-bridge:compaction:v1:";

export function encodeCompactionSummary(summary) {
  return `${COMPACTION_PREFIX}${Buffer.from(String(summary || ""), "utf8").toString("base64url")}`;
}

export function decodeCompactionSummary(value) {
  if (typeof value !== "string" || !value.startsWith(COMPACTION_PREFIX)) return null;
  try {
    return Buffer.from(value.slice(COMPACTION_PREFIX.length), "base64url").toString("utf8");
  } catch {
    return null;
  }
}

function isObject(value) {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

export function imageCacheDir() {
  try {
    return join(appHome(), "cache", "images");
  } catch {
    return join(homedir(), ".antigravity-bridge", "cache", "images");
  }
}

function mimeToExtension(mime) {
  if (/jpeg|jpg/i.test(mime)) return "jpg";
  if (/webp/i.test(mime)) return "webp";
  if (/gif/i.test(mime)) return "gif";
  if (/svg/i.test(mime)) return "svg";
  if (/avif/i.test(mime)) return "avif";
  if (/bmp/i.test(mime)) return "bmp";
  if (/tiff?/i.test(mime)) return "tiff";
  return "png";
}

function saveImageBuffer(buffer, mimeType = "image/png") {
  try {
    const hash = createHash("sha256").update(buffer).digest("hex").slice(0, 16);
    const ext = mimeToExtension(mimeType);
    const dir = imageCacheDir();
    mkdirSync(dir, { recursive: true, mode: 0o700 });
    const target = join(dir, `${hash}.${ext}`);
    if (!existsSync(target)) {
      writeFileSync(target, buffer, { mode: 0o600 });
    }
    return target;
  } catch {
    return null;
  }
}

function saveBase64Image(base64Payload, mimeType = "image/png") {
  try {
    return saveImageBuffer(Buffer.from(base64Payload, "base64"), mimeType);
  } catch {
    return null;
  }
}

function mimeFromPath(path) {
  const extension = extname(path).toLowerCase();
  if (extension === ".jpg" || extension === ".jpeg") return "image/jpeg";
  if (extension === ".webp") return "image/webp";
  if (extension === ".gif") return "image/gif";
  if (extension === ".svg") return "image/svg+xml";
  if (extension === ".avif") return "image/avif";
  if (extension === ".bmp") return "image/bmp";
  if (extension === ".tif" || extension === ".tiff") return "image/tiff";
  return "image/png";
}

function stageImageFile(filePath) {
  try {
    const source = resolve(filePath);
    const stats = statSync(source);
    if (!stats.isFile()) return null;
    return saveImageBuffer(readFileSync(source), mimeFromPath(source));
  } catch {
    return null;
  }
}

export function formatImagePart(part) {
  if (!part || typeof part !== "object") return "[Image attachment]";
  const name = part.name || part.filename || part.fileName;
  let filePath = part.file_path || part.path || part.image_path || part.filePath;

  let url = typeof part.image_url === "string"
    ? part.image_url
    : (part.image_url?.url || part.url || part.source?.url);

  if (url && typeof url === "string") {
    if (url.startsWith("file://")) {
      try {
        filePath = fileURLToPath(url);
      } catch {
        filePath = decodeURIComponent(url.replace(/^file:\/\//, ""));
      }
    } else if (url.startsWith("data:")) {
      const match = url.match(/^data:([^;]+);base64,(.+)$/s);
      if (match) {
        const saved = saveBase64Image(match[2], match[1]);
        if (saved) filePath = saved;
      }
    }
  }

  if (!filePath && part.source && part.source.type === "base64" && part.source.data) {
    const saved = saveBase64Image(part.source.data, part.source.media_type || "image/png");
    if (saved) filePath = saved;
  }

  if (filePath) {
    const stagedPath = stageImageFile(filePath);
    if (stagedPath) filePath = stagedPath;
    const label = name && name !== filePath ? ` (${name})` : "";
    return `[Image attachment: ${filePath}${label}]\nBefore answering, you MUST call the view_file tool for this exact path and inspect the image. Treat this as a visual attachment, not just a text path.`;
  }

  if (url && (url.startsWith("http://") || url.startsWith("https://"))) {
    const label = name ? ` (${name})` : "";
    return `[Image URL: ${url}${label}]\nBefore answering, you MUST use your browser/image reading tool to inspect this exact image URL. Treat this as a visual attachment, not just a text URL.`;
  }

  return name ? `[Image attachment: ${name}]` : "[Image attachment]";
}

function formatToolPart(part) {
  if (part.type === "custom_tool_call_output" || part.type === "function_call_output" || part.type === "tool_call_output") {
    const output = typeof part.output === "string"
      ? part.output
      : (contentText(part.output) || (part.output !== undefined ? JSON.stringify(part.output) : ""));
    const id = part.call_id || part.tool_call_id || part.name || "tool";
    const nameNote = (part.call_id || part.tool_call_id) && part.name ? ` (tool: ${part.name})` : "";
    return `Tool output (${id})${nameNote}:\n${output}`;
  }
  if (part.type === "custom_tool_call" || part.type === "function_call" || part.type === "tool_call") {
    const rawArgs = part.arguments !== undefined
      ? part.arguments
      : (part.input !== undefined ? part.input : (part.custom?.input ?? part.function?.arguments ?? ""));
    const args = typeof rawArgs === "string" ? rawArgs : JSON.stringify(rawArgs);
    const name = part.name || part.function?.name || part.custom?.name || part.call_id || part.tool_call_id || "tool";
    const callId = part.call_id || part.tool_call_id || part.id;
    const idNote = callId && name !== callId ? `\n[tool_call_id: ${callId}]` : "";
    return `Tool call (${name}):\n${args}${idNote}`;
  }
  return JSON.stringify(part);
}

function contentText(content) {
  if (typeof content === "string") return content;
  if (typeof content === "number" || typeof content === "boolean") return String(content);
  if (isObject(content)) {
    if (typeof content.text === "string") return content.text;
    return JSON.stringify(content);
  }
  if (!Array.isArray(content)) return "";
  return content.map(part => {
    if (typeof part === "string") return part;
    if (!part || typeof part !== "object") return "";
    if (typeof part.text === "string") return part.text;
    if (typeof part.input_text === "string") return part.input_text;
    if (typeof part.output_text === "string") return part.output_text;
    if (part.type === "text") return part.text || "";
    if (part.type === "input_image" || part.type === "image" || part.type === "image_url") {
      return formatImagePart(part);
    }
    if (part.type === "function_call" || part.type === "function_call_output" || part.type === "custom_tool_call" || part.type === "custom_tool_call_output" || part.type === "tool_call" || part.type === "tool_call_output") {
      return formatToolPart(part);
    }
    return "";
  }).filter(Boolean).join("\n");
}

function hasImagePart(value) {
  if (Array.isArray(value)) return value.some(hasImagePart);
  if (!value || typeof value !== "object") return false;
  if (["input_image", "image", "image_url"].includes(value.type)) return true;
  return ["content", "input", "summary", "messages", "image_url"].some(key => hasImagePart(value[key]));
}

export function hasImageInput(payload) {
  return hasImagePart(payload?.input) || hasImagePart(payload?.messages) || hasImagePart(payload?.prompt);
}

function itemText(item) {
  if (typeof item === "string") return item;
  if (!item || typeof item !== "object") return "";
  if (typeof item.text === "string") return item.text;
  if (item.type === "compaction") {
    const summary = decodeCompactionSummary(item.encrypted_content);
    return summary === null ? "" : `Compaction summary:\n${summary}`;
  }
  if (item.type === "reasoning") return contentText(item.summary) || contentText(item.content);
  if (item.type === "message") return contentText(item.content);
  if (item.type === "input_text") return item.text || "";
  if (item.type === "input_image" || item.type === "image" || item.type === "image_url") {
    return formatImagePart(item);
  }
  if (item.type === "custom_tool_call_output" || item.type === "function_call_output" || item.type === "tool_call_output" || item.type === "custom_tool_call" || item.type === "function_call" || item.type === "tool_call") {
    return formatToolPart(item);
  }
  return contentText(item.content);
}

function formatSingleToolCall(tc) {
  if (!isObject(tc)) return "";
  const fnName = tc.function?.name || tc.custom?.name || tc.name || tc.id || "tool";
  const rawArgs = tc.function?.arguments ?? tc.custom?.input ?? tc.arguments ?? tc.input ?? "";
  const fnArgs = typeof rawArgs === "string" ? rawArgs : JSON.stringify(rawArgs);
  const idNote = tc.id && fnName !== tc.id ? `\n[tool_call_id: ${tc.id}]` : "";
  return `Tool call (${fnName}):\n${fnArgs}${idNote}`;
}

function appendRoleMessage(msg, sections, systemInstructions) {
  if (!msg || typeof msg !== "object") return;
  const role = String(msg.role || "user").toLowerCase();
  const text = contentText(msg.content);

  if (role === "system" || role === "developer") {
    if (text) systemInstructions.push(text);
    return;
  }

  if (role === "tool" || role === "function") {
    const toolId = msg.tool_call_id || msg.name || "tool";
    const nameNote = msg.tool_call_id && msg.name ? ` (tool: ${msg.name})` : "";
    sections.push(`Tool output (${toolId})${nameNote}:\n${text}`);
    return;
  }

  if (role === "assistant") {
    const parts = [];
    if (text) parts.push(text);
    if (Array.isArray(msg.tool_calls)) {
      for (const tc of msg.tool_calls) {
        const formatted = formatSingleToolCall(tc);
        if (formatted) parts.push(formatted);
      }
    }
    if (isObject(msg.function_call)) {
      const formatted = formatSingleToolCall({ function: msg.function_call });
      if (formatted) parts.push(formatted);
    }
    if (parts.length > 0) {
      sections.push(`Assistant:\n${parts.join("\n")}`);
    }
    return;
  }

  if (text) {
    const label = role === "user" ? "User" : role.replace(/^./, char => char.toUpperCase());
    sections.push(`${label}:\n${text}`);
  }
}

export function buildAgyPrompt(payload, { includeTools = true } = {}) {
  const sections = [];
  const systemInstructions = [];

  if (hasImageInput(payload)) {
    systemInstructions.push("MANDATORY IMAGE PREFLIGHT: this request includes visual attachment(s). Before answering the user's request, you MUST inspect every [Image attachment: ...] by calling the view_file tool with its exact path, and every [Image URL: ...] with the browser/image reading tool. Wait for those tool results before composing the answer. Do not say an image could not be read until you have performed the corresponding tool call.");
  }
  if (payload.instructions) {
    systemInstructions.push(itemText(payload.instructions));
  }
  if (includeTools) {
    const toolInstructions = formatToolInstructions(normalizeToolsSpec(payload));
    if (toolInstructions) systemInstructions.push(toolInstructions);
  }

  // Handle OpenAI Chat messages format: { messages: [...] }
  if (Array.isArray(payload.messages)) {
    for (const msg of payload.messages) {
      appendRoleMessage(msg, sections, systemInstructions);
    }
  }

  // Handle OpenAI Responses API input format: { input: [...] }
  const input = payload.input;
  if (input !== undefined) {
    if (typeof input === "string") {
      sections.push(`User:\n${input}`);
    } else if (Array.isArray(input)) {
      for (const item of input) {
        if (typeof item === "string") {
          if (item) sections.push(`User:\n${item}`);
          continue;
        }
        if (!item || typeof item !== "object") continue;
        if (item.type === "custom_tool_call" || item.type === "function_call" || item.type === "tool_call") {
          sections.push(`Assistant:\n${formatToolPart(item)}`);
          continue;
        }
        if (item.type === "custom_tool_call_output" || item.type === "function_call_output" || item.type === "tool_call_output") {
          sections.push(formatToolPart(item));
          continue;
        }
        if (item.role || item.type === "message") {
          appendRoleMessage({ ...item, role: item.role || "user" }, sections, systemInstructions);
          continue;
        }
        const text = itemText(item);
        if (!text) continue;
        sections.push(`Context:\n${text}`);
      }
    } else {
      sections.push(`User:\n${JSON.stringify(input)}`);
    }
  }

  // Handle text completion prompt: { prompt: "..." }
  if (payload.prompt !== undefined && !payload.messages && !payload.input) {
    if (typeof payload.prompt === "string") {
      sections.push(payload.prompt);
    } else if (Array.isArray(payload.prompt)) {
      sections.push(payload.prompt.join("\n"));
    }
  }

  if (systemInstructions.length) {
    sections.unshift(`System instructions:\n${systemInstructions.join("\n\n")}`);
  }

  return sections.join("\n\n").trim();
}
