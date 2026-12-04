import { randomUUID } from "node:crypto";

function isObject(value) {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

export function makeToolCallId() {
  return `call_${randomUUID().replaceAll("-", "").slice(0, 24)}`;
}

function normalizeToolDefinition(tool) {
  if (!isObject(tool)) return null;
  if (tool.type === "custom") {
    const custom = isObject(tool.custom) ? tool.custom : tool;
    const name = typeof custom.name === "string" ? custom.name.trim() : "";
    if (!name) return null;
    return {
      type: "custom",
      name,
      description: typeof custom.description === "string" ? custom.description : "",
      format: custom.format ?? null,
    };
  }

  // OpenAI Chat Completions: { type: "function", function: { name, ... } }
  // OpenAI Responses API: { type: "function", name, ... }
  // Legacy functions array: { name, description, parameters }
  const fn = isObject(tool.function) ? tool.function : tool;
  const name = typeof fn.name === "string" ? fn.name.trim() : "";
  if (!name) return null;
  return {
    type: "function",
    name,
    description: typeof fn.description === "string" ? fn.description : "",
    parameters: fn.parameters !== undefined ? fn.parameters : null,
    strict: Boolean(fn.strict),
  };
}

function normalizeToolChoice(payload) {
  const raw = payload?.tool_choice !== undefined ? payload.tool_choice : payload?.function_call;
  if (raw === undefined || raw === null) return "auto";
  if (typeof raw === "string") {
    const lower = raw.trim().toLowerCase();
    if (lower === "none" || lower === "auto" || lower === "required") return lower;
    return "auto";
  }
  if (!isObject(raw)) return "auto";
  if (raw.type === "allowed_tools" && Array.isArray(raw.tools)) {
    const names = raw.tools
      .map(t => (isObject(t?.function) ? t.function.name : t?.name) || "")
      .map(name => String(name).trim())
      .filter(Boolean);
    return {
      type: "allowed_tools",
      mode: raw.mode === "required" ? "required" : "auto",
      names,
    };
  }
  if (raw.type === "custom") {
    const name = String(raw.custom?.name || raw.name || "").trim();
    if (name) return { type: "custom", name };
  }
  if (raw.type === "function" || typeof raw.name === "string" || isObject(raw.function)) {
    const name = String(raw.function?.name || raw.name || "").trim();
    if (name) return { type: "function", name };
  }
  return "auto";
}

export function normalizeToolsSpec(payload) {
  const hasTools = Array.isArray(payload?.tools);
  const hasFunctions = Array.isArray(payload?.functions);
  const isLegacyFunctions = !hasTools && hasFunctions;
  const rawTools = hasTools ? payload.tools : (hasFunctions ? payload.functions : []);
  const tools = rawTools.map(normalizeToolDefinition).filter(Boolean);
  const toolChoice = normalizeToolChoice(payload);
  const parallelToolCalls = payload?.parallel_tool_calls !== false;

  const declaredNames = new Set(tools.map(t => t.name));
  let allowedNames = new Set(declaredNames);
  if (isObject(toolChoice)) {
    if (toolChoice.type === "function" || toolChoice.type === "custom") {
      allowedNames = new Set([toolChoice.name]);
    } else if (toolChoice.type === "allowed_tools") {
      allowedNames = new Set(toolChoice.names.filter(name => declaredNames.has(name)));
    }
  }

  const active = tools.length > 0 && toolChoice !== "none" && allowedNames.size > 0;
  const forced = active && (
    toolChoice === "required"
    || (isObject(toolChoice) && (
      toolChoice.type === "function"
      || toolChoice.type === "custom"
      || (toolChoice.type === "allowed_tools" && toolChoice.mode === "required")
    ))
  );

  return {
    tools,
    toolByName: new Map(tools.map(t => [t.name, t])),
    isLegacyFunctions,
    toolChoice,
    parallelToolCalls,
    declaredNames,
    allowedNames,
    active,
    forced,
  };
}

export function formatToolInstructions(spec) {
  if (!spec || spec.tools.length === 0) return "";

  if (spec.toolChoice === "none") {
    return "External client tools are disabled for this turn (tool_choice: none). Do NOT emit <tool_calls> or call any external tools; answer directly in plain text.";
  }

  if (!spec.active) return "";

  const lines = [
    "EXTERNAL CLIENT TOOLS:",
    "The caller has supplied external tool definitions that are executed by the caller, NOT by AGY.",
    "Do NOT claim you lack access to these tools, and do NOT substitute your own internal shell/workspace tools when an external tool applies.",
    "Available external tools:",
  ];

  for (const tool of spec.tools) {
    if (!spec.allowedNames.has(tool.name)) continue;
    const entry = {
      name: tool.name,
      type: tool.type,
      ...(tool.description ? { description: tool.description } : {}),
      ...(tool.type === "function" && tool.parameters ? { parameters: tool.parameters } : {}),
      ...(tool.type === "custom" && tool.format ? { format: tool.format } : {}),
      ...(tool.strict ? { strict: true } : {}),
    };
    lines.push(JSON.stringify(entry));
  }

  if (spec.toolChoice === "required") {
    lines.push("TOOL CHOICE CONSTRAINT: You MUST call at least one of the listed tools. Do not reply with plain text only.");
  } else if (isObject(spec.toolChoice) && (spec.toolChoice.type === "function" || spec.toolChoice.type === "custom")) {
    lines.push(`TOOL CHOICE CONSTRAINT: You MUST call the tool "${spec.toolChoice.name}".`);
  } else if (isObject(spec.toolChoice) && spec.toolChoice.type === "allowed_tools") {
    const modeLabel = spec.toolChoice.mode === "required" ? "You MUST call one of" : "You may only call";
    lines.push(`TOOL CHOICE CONSTRAINT: ${modeLabel}: ${spec.toolChoice.names.join(", ")}.`);
  } else {
    lines.push("TOOL CHOICE: auto. Call tools when needed; otherwise reply directly in plain text without any tool call tags.");
  }

  if (!spec.parallelToolCalls) {
    lines.push("PARALLEL TOOL CALLS DISABLED: Emit at most ONE tool call in this turn.");
  }

  lines.push(
    "HOW TO CALL TOOLS:",
    "When calling one or more tools, output a <tool_calls> block containing a valid JSON array of tool call objects, then stop immediately without inventing tool outputs:",
    "<tool_calls>",
    '[{"name": "<tool_name>", "arguments": {<json_arguments_object>}}]',
    "</tool_calls>",
    'For a custom tool (type: "custom"), use {"name": "<tool_name>", "input": "<string_input>"}.'
  );

  return lines.join("\n");
}

function stripCodeFences(text) {
  const trimmed = String(text || "").trim();
  const match = trimmed.match(/^```(?:json|xml)?\s*\r?\n?([\s\S]*?)\r?\n?```$/i);
  return match ? match[1].trim() : trimmed;
}

function normalizeParsedToolCall(item, spec) {
  if (!isObject(item)) return null;
  const rawName = item.name || item.function?.name || item.custom?.name || item.tool_name;
  const name = typeof rawName === "string" ? rawName.trim() : "";
  if (!name || !spec.allowedNames.has(name)) return null;

  const toolDef = spec.toolByName.get(name);
  const rawId = typeof item.id === "string" && item.id.trim()
    ? item.id.trim()
    : (typeof item.call_id === "string" && item.call_id.trim() ? item.call_id.trim() : "");
  const id = rawId || makeToolCallId();

  if (toolDef?.type === "custom") {
    const rawInput = item.input !== undefined
      ? item.input
      : (item.custom?.input !== undefined ? item.custom.input : (item.arguments !== undefined ? item.arguments : ""));
    const input = typeof rawInput === "string" ? rawInput : JSON.stringify(rawInput ?? "");
    return { id, type: "custom", name, input };
  }

  const rawArgs = item.arguments !== undefined
    ? item.arguments
    : (item.function?.arguments !== undefined ? item.function.arguments : item.input);
  let args;
  if (rawArgs === undefined || rawArgs === null) {
    args = "{}";
  } else if (typeof rawArgs === "string") {
    const trimmed = rawArgs.trim();
    args = trimmed || "{}";
  } else {
    args = JSON.stringify(rawArgs);
  }

  return { id, type: "function", name, arguments: args };
}

function extractCallsFromJsonString(rawJson, spec) {
  const cleaned = stripCodeFences(rawJson);
  if (!cleaned) return [];
  let parsed;
  try {
    parsed = JSON.parse(cleaned);
  } catch {
    return [];
  }
  const items = Array.isArray(parsed)
    ? parsed
    : (isObject(parsed) && Array.isArray(parsed.tool_calls) ? parsed.tool_calls : [parsed]);
  return items.map(item => normalizeParsedToolCall(item, spec)).filter(Boolean);
}

export function parseToolCallsFromText(text, spec) {
  const source = String(text || "");
  if (!spec?.active) {
    return { text: source, toolCalls: [] };
  }

  const toolCalls = [];
  const removals = [];
  const tagRegex = /<(tool_calls|tool_call)\b[^>]*>([\s\S]*?)<\/\1>/gi;

  for (const match of source.matchAll(tagRegex)) {
    const calls = extractCallsFromJsonString(match[2], spec);
    if (calls.length > 0) {
      toolCalls.push(...calls);
      removals.push([match.index, match.index + match[0].length]);
    }
  }

  // Handle an unclosed <tool_calls> / <tool_call> tag at the end of the response
  if (removals.length === 0) {
    const unclosedMatch = source.match(/<(tool_calls|tool_call)\b[^>]*>([\s\S]*)$/i);
    if (unclosedMatch) {
      const calls = extractCallsFromJsonString(unclosedMatch[2], spec);
      if (calls.length > 0) {
        toolCalls.push(...calls);
        removals.push([unclosedMatch.index, source.length]);
      }
    }
  }

  let cleanText = source;
  if (removals.length > 0) {
    let cursor = 0;
    let out = "";
    for (const [start, end] of removals) {
      out += source.slice(cursor, start);
      cursor = end;
    }
    out += source.slice(cursor);
    cleanText = out.trim();
  } else if (spec.forced) {
    // Fallback when tool_choice requires a tool call and the model emitted raw/fenced JSON
    const calls = extractCallsFromJsonString(source, spec);
    if (calls.length > 0) {
      toolCalls.push(...calls);
      cleanText = "";
    } else if (isObject(spec.toolChoice) && (spec.toolChoice.type === "function" || spec.toolChoice.type === "custom")) {
      const cleaned = stripCodeFences(source);
      try {
        const parsed = JSON.parse(cleaned);
        if (isObject(parsed)) {
          const single = normalizeParsedToolCall(
            spec.toolChoice.type === "custom"
              ? { name: spec.toolChoice.name, input: JSON.stringify(parsed) }
              : { name: spec.toolChoice.name, arguments: parsed },
            spec
          );
          if (single) {
            toolCalls.push(single);
            cleanText = "";
          }
        }
      } catch {
        // Not valid JSON; leave as plain text
      }
    }
  }

  const finalCalls = !spec.parallelToolCalls && toolCalls.length > 1
    ? toolCalls.slice(0, 1)
    : toolCalls;

  return { text: cleanText, toolCalls: finalCalls };
}

const OPEN_TAG_PREFIXES = ["<tool_calls>", "<tool_call>"];

function isOpenTagPrefix(tail) {
  const lower = tail.toLowerCase();
  return OPEN_TAG_PREFIXES.some(tag => tag.startsWith(lower))
    || /^<tool_calls?(?:\s[^>]*)?$/i.test(tail);
}

export class ToolCallStreamParser {
  constructor(spec) {
    this.spec = spec;
    this.buffer = "";
    this.state = spec?.forced ? "forced_buffer" : "text";
    this.closingRegex = null;
    this.hasEmittedText = false;
    this.sawAnyInput = false;
    this.streamedToolCalls = [];
  }

  push(delta) {
    if (!delta) return { textDeltas: [] };
    this.sawAnyInput = true;
    this.buffer += delta;

    if (this.state === "forced_buffer") {
      return { textDeltas: [] };
    }

    const textDeltas = [];
    while (this.buffer.length > 0) {
      if (this.state === "in_tag") {
        const closeMatch = this.closingRegex.exec(this.buffer);
        if (!closeMatch) break;

        const end = closeMatch.index + closeMatch[0].length;
        const block = this.buffer.slice(0, end);
        this.buffer = this.buffer.slice(end);
        this.state = "text";
        this.closingRegex = null;

        const parsed = parseToolCallsFromText(block, this.spec);
        if (parsed.toolCalls.length > 0) {
          this.streamedToolCalls.push(...parsed.toolCalls);
        } else {
          textDeltas.push(block);
          this.hasEmittedText = true;
        }
        continue;
      }

      // state === "text"
      const openMatch = /<(tool_calls|tool_call)\b[^>]*>/i.exec(this.buffer);
      if (openMatch) {
        const before = this.buffer.slice(0, openMatch.index);
        if (before && (this.hasEmittedText || before.trim().length > 0)) {
          textDeltas.push(before);
          this.hasEmittedText = true;
        }
        const tagName = openMatch[1].toLowerCase();
        this.closingRegex = new RegExp(`</${tagName}>`, "i");
        this.buffer = this.buffer.slice(openMatch.index);
        this.state = "in_tag";
        continue;
      }

      const ltIdx = this.buffer.lastIndexOf("<");
      if (ltIdx >= 0) {
        const tail = this.buffer.slice(ltIdx);
        if (isOpenTagPrefix(tail)) {
          const prefix = this.buffer.slice(0, ltIdx);
          if (prefix && (this.hasEmittedText || prefix.trim().length > 0)) {
            textDeltas.push(prefix);
            this.hasEmittedText = true;
            this.buffer = tail;
          }
          break;
        }
      }

      if ((!this.hasEmittedText || this.streamedToolCalls.length > 0) && !this.buffer.trim()) {
        // Hold leading or post-tool-call whitespace until non-whitespace text or a tool tag arrives
        break;
      }

      textDeltas.push(this.buffer);
      this.hasEmittedText = true;
      this.buffer = "";
      break;
    }

    return { textDeltas };
  }

  finish(finalResponseText = "") {
    if (!this.sawAnyInput) {
      const parsed = parseToolCallsFromText(finalResponseText, this.spec);
      return {
        textDeltas: parsed.text ? [parsed.text] : [],
        toolCalls: parsed.toolCalls,
      };
    }

    if (this.state === "forced_buffer") {
      const parsed = parseToolCallsFromText(this.buffer || finalResponseText, this.spec);
      this.buffer = "";
      return {
        textDeltas: parsed.text ? [parsed.text] : [],
        toolCalls: parsed.toolCalls,
      };
    }

    const textDeltas = [];
    if (this.buffer.length > 0) {
      if (this.state === "in_tag") {
        const parsed = parseToolCallsFromText(this.buffer, this.spec);
        if (parsed.toolCalls.length > 0) {
          this.streamedToolCalls.push(...parsed.toolCalls);
        } else if (this.hasEmittedText || this.buffer.trim().length > 0) {
          textDeltas.push(this.buffer);
        }
      } else if (!(this.streamedToolCalls.length > 0 && !this.buffer.trim())) {
        if (this.hasEmittedText || this.buffer.trim().length > 0) {
          textDeltas.push(this.buffer);
        }
      }
      this.buffer = "";
    }

    const toolCalls = !this.spec?.parallelToolCalls && this.streamedToolCalls.length > 1
      ? this.streamedToolCalls.slice(0, 1)
      : this.streamedToolCalls;

    return { textDeltas, toolCalls };
  }
}
