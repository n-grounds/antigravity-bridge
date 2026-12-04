import { chmodSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import assert from "node:assert/strict";
import { parseAgyLine } from "../src/agy.mjs";
import {
  buildAgyPrompt,
  decodeCompactionSummary,
  encodeCompactionSummary,
  hasImageInput,
} from "../src/prompt.mjs";
import {
  normalizeToolsSpec,
  parseToolCallsFromText,
  ToolCallStreamParser,
} from "../src/tools.mjs";
import {
  formatOpenAIModel,
  formatOpenAIModelsList,
  parseAgyModels,
  routeId,
  agyModelId,
} from "../src/models.mjs";
import { createBridgeServer, listenBridge, resolveModel } from "../src/server.mjs";

async function closeServer(server) {
  if (!server.listening) return;
  await new Promise(resolve => server.close(resolve));
}

test("parses AGY stream-json events", () => {
  assert.equal(parseAgyLine('{"event":"step_update","step_update":{"text_delta":"ok"}}').kind, "step");
  assert.equal(parseAgyLine('{"event":"result","result":{"status":"SUCCESS"}}').kind, "result");
  assert.equal(parseAgyLine('{"event":"init","conversation_id":"c-123"}').kind, "init");
  assert.equal(parseAgyLine("not json").kind, "unknown");
});

test("parses the live agy models table shape including spinner and ANSI codes", () => {
  const rawOutput = "⠋ Fetching available models...gemini-3.8-flash-high     Gemini 3.8 Flash (High)\n" +
    "gemini-3.8-flash-medium   Gemini 3.8 Flash (Medium)\n" +
    "claude-sonnet-4-6         Claude Sonnet 4.6 (Thinking)\n";
  const models = parseAgyModels(rawOutput);
  assert.equal(models.length, 3);
  assert.equal(models[0].id, "gemini-3.8-flash-high");
  assert.equal(models[1].id, "gemini-3.8-flash-medium");
  assert.equal(models[2].id, "claude-sonnet-4-6");
});

test("formats OpenAI model objects and list", () => {
  const single = formatOpenAIModel("gemini-3.8-flash-high");
  assert.equal(single.id, "gemini-3.8-flash-high");
  assert.equal(single.object, "model");
  assert.equal(single.owned_by, "antigravity");

  const list = formatOpenAIModelsList([{ id: "gemini-3.8-flash-high", displayName: "Gemini 3.8 Flash (High)" }]);
  assert.equal(list.object, "list");
  assert.ok(Array.isArray(list.data));
  assert.ok(list.data.some(m => m.id === "gemini-3.8-flash-high"));
  assert.ok(list.data.some(m => m.id === "antigravity/gemini-3.8-flash-high"));
});

test("resolves model ids with or without antigravity/ prefix", () => {
  const catalog = [
    { id: "gemini-3.8-flash-high", displayName: "Gemini 3.8 Flash (High)" },
    { id: "claude-sonnet-4-6", displayName: "Claude Sonnet 4.6" },
  ];
  assert.equal(resolveModel({ model: "gemini-3.8-flash-high" }, catalog).agy, "gemini-3.8-flash-high");
  assert.equal(resolveModel({ model: "antigravity/gemini-3.8-flash-high" }, catalog).agy, "gemini-3.8-flash-high");
  assert.equal(resolveModel({ model: "claude-sonnet-4-6" }, catalog).agy, "claude-sonnet-4-6");

  assert.throws(() => resolveModel({ model: "unknown-model" }, catalog), /Unknown model/);
  assert.throws(() => resolveModel({}, catalog), /model is required/);
});

test("builds a prompt from OpenAI Chat messages input", () => {
  const prompt = buildAgyPrompt({
    messages: [
      { role: "system", content: "You are a helpful coding assistant." },
      { role: "user", content: "Hello world in python" },
      { role: "assistant", content: "print('Hello, world!')" },
      { role: "user", content: "Now in javascript" },
    ],
  });
  assert.match(prompt, /System instructions:\n.*You are a helpful coding assistant\./);
  assert.match(prompt, /User:\nHello world in python/);
  assert.match(prompt, /Assistant:\nprint\('Hello, world!'\)/);
  assert.match(prompt, /User:\nNow in javascript/);
});

test("builds a prompt from text completions prompt", () => {
  const prompt = buildAgyPrompt({
    prompt: "Write a haiku about code",
  });
  assert.equal(prompt, "Write a haiku about code");
});

test("builds a prompt from Responses input", () => {
  const prompt = buildAgyPrompt({
    instructions: "Be concise.",
    input: [{ role: "user", content: [{ type: "input_text", text: "Reply AGY_OK" }] }],
  });
  assert.match(prompt, /System instructions/);
  assert.match(prompt, /Reply AGY_OK/);
});

test("formats tool_calls in OpenAI chat messages", () => {
  const prompt = buildAgyPrompt({
    messages: [
      {
        role: "assistant",
        content: "Checking files",
        tool_calls: [
          {
            id: "call_123",
            type: "function",
            function: { name: "ls", arguments: '{"path":"."}' },
          },
        ],
      },
      {
        role: "tool",
        tool_call_id: "call_123",
        content: "index.js package.json",
      },
    ],
  });
  assert.match(prompt, /Assistant:\nChecking files\nTool call \(ls\):\n\{"path":"\."\}/);
  assert.match(prompt, /Tool output \(call_123\):\nindex\.js package\.json/);
});

test("extracts image parts and detects image input", () => {
  const payload = {
    messages: [
      {
        role: "user",
        content: [
          { type: "text", text: "What is this?" },
          { type: "image_url", image_url: { url: "https://example.com/test.png" } },
        ],
      },
    ],
  };
  assert.equal(hasImageInput(payload), true);
  const prompt = buildAgyPrompt(payload);
  assert.match(prompt, /MANDATORY IMAGE PREFLIGHT/);
  assert.match(prompt, /\[Image URL: https:\/\/example\.com\/test\.png\]/);
});

test("compaction encoding and decoding round-trip", () => {
  const summary = "State checkpoint: finished step 1";
  const encoded = encodeCompactionSummary(summary);
  assert.equal(decodeCompactionSummary(encoded), summary);
});

test("OpenAI /v1/ API server: /healthz, /v1/models, /v1/chat/completions (streaming and non-streaming)", async () => {
  const agyDir = mkdtempSync(join(tmpdir(), "agy-mock-"));
  const agyPath = join(agyDir, "agy");

  // Mock agy CLI script that inspects command line args and handles stream-json
  writeFileSync(agyPath, `#!/usr/bin/env node
const modelIdx = process.argv.indexOf("--model");
const model = modelIdx >= 0 ? process.argv[modelIdx + 1] : "default-model";
const effortIdx = process.argv.indexOf("--effort");
const effort = effortIdx >= 0 ? process.argv[effortIdx + 1] : "none";

process.stdin.setEncoding("utf8");
let buffer = "";
process.stdin.on("data", chunk => {
  buffer += chunk;
  const lines = buffer.split("\\n");
  buffer = lines.pop();
  for (const line of lines) {
    if (!line.trim()) continue;
    const msg = JSON.parse(line);
    if (msg.event === "user") {
      const convId = "conv-12345";
      const userText = typeof msg.message?.content === "string" ? msg.message.content : JSON.stringify(msg.message);
      const reply = "Reply from " + model + " [effort:" + effort + "]: echoing " + userText.slice(0, 30);
      
      const outLines = [
        JSON.stringify({ event: "init", conversation_id: convId }),
        JSON.stringify({ event: "step_update", step_update: { conversation_id: convId, text_delta: "Chunk1: " } }),
        JSON.stringify({ event: "step_update", step_update: { conversation_id: convId, text_delta: reply } }),
        JSON.stringify({ event: "result", result: { status: "SUCCESS", response: "Chunk1: " + reply, conversation_id: convId, usage: { input_tokens: 15, output_tokens: 10, total_tokens: 25 } } }),
      ];
      process.stdout.write(outLines.join("\\n") + "\\n", () => process.exit(0));
    }
  }
});
`);
  chmodSync(agyPath, 0o700);

  const config = {
    host: "127.0.0.1",
    port: 0,
    agyPath,
    cwd: process.cwd(),
    mode: "accept-edits",
    requestTimeoutSec: 10,
  };
  const catalog = [
    { id: "gemini-3.8-flash-high", displayName: "Gemini 3.8 Flash (High)" },
    { id: "claude-sonnet-4-6", displayName: "Claude Sonnet 4.6" },
  ];
  const bridge = createBridgeServer(config, catalog);
  await listenBridge(bridge, config);
  const port = bridge.address().port;
  const baseUrl = `http://127.0.0.1:${port}`;

  try {
    // 1. Test /healthz
    const healthRes = await fetch(`${baseUrl}/healthz`);
    assert.equal(healthRes.status, 200);
    const healthJson = await healthRes.json();
    assert.equal(healthJson.ok, true);
    assert.equal(healthJson.service, "antigravity-bridge");
    assert.equal(healthJson.model_count, 2);

    // 2. Test GET /v1/models
    const modelsRes = await fetch(`${baseUrl}/v1/models`);
    assert.equal(modelsRes.status, 200);
    const modelsJson = await modelsRes.json();
    assert.equal(modelsJson.object, "list");
    assert.ok(modelsJson.data.some(m => m.id === "gemini-3.8-flash-high"));
    assert.ok(modelsJson.data.some(m => m.id === "claude-sonnet-4-6"));

    // 3. Test GET /v1/models/:model
    const singleModelRes = await fetch(`${baseUrl}/v1/models/gemini-3.8-flash-high`);
    assert.equal(singleModelRes.status, 200);
    const singleModelJson = await singleModelRes.json();
    assert.equal(singleModelJson.id, "gemini-3.8-flash-high");
    assert.equal(singleModelJson.object, "model");

    const notFoundModelRes = await fetch(`${baseUrl}/v1/models/nonexistent-model`);
    assert.equal(notFoundModelRes.status, 404);

    // 4. Test POST /v1/chat/completions (Non-streaming)
    const chatRes = await fetch(`${baseUrl}/v1/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        model: "gemini-3.8-flash-high",
        messages: [{ role: "user", content: "Hello Antigravity" }],
        reasoning_effort: "high",
        stream: false,
      }),
    });
    assert.equal(chatRes.status, 200);
    const chatJson = await chatRes.json();
    assert.equal(chatJson.object, "chat.completion");
    assert.equal(chatJson.model, "gemini-3.8-flash-high");
    assert.equal(chatJson.choices.length, 1);
    assert.equal(chatJson.choices[0].finish_reason, "stop");
    assert.match(chatJson.choices[0].message.content, /Chunk1: Reply from gemini-3\.8-flash-high \[effort:high\]/);
    assert.equal(chatJson.usage.prompt_tokens, 15);
    assert.equal(chatJson.usage.completion_tokens, 10);
    assert.equal(chatJson.usage.total_tokens, 25);

    // 5. Test POST /v1/chat/completions (Streaming SSE)
    const streamRes = await fetch(`${baseUrl}/v1/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        model: "claude-sonnet-4-6",
        messages: [{ role: "user", content: "Stream test" }],
        stream: true,
      }),
    });
    assert.equal(streamRes.status, 200);
    assert.match(streamRes.headers.get("content-type"), /text\/event-stream/);
    const streamText = await streamRes.text();
    const lines = streamText.split("\n");
    const dataLines = lines.filter(l => l.startsWith("data: "));
    assert.ok(dataLines.length >= 3);
    assert.equal(dataLines[dataLines.length - 1], "data: [DONE]");

    // Verify first chunk has assistant role
    const firstChunk = JSON.parse(dataLines[0].slice(6));
    assert.equal(firstChunk.object, "chat.completion.chunk");
    assert.equal(firstChunk.choices[0].delta.role, "assistant");

    // Verify final chunk before [DONE] has finish_reason "stop"
    const finishChunk = JSON.parse(dataLines[dataLines.length - 2].slice(6));
    assert.equal(finishChunk.choices[0].finish_reason, "stop");

    // 6. Test POST /v1/completions (Text completion)
    const cmplRes = await fetch(`${baseUrl}/v1/completions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        model: "gemini-3.8-flash-high",
        prompt: "Complete this sentence",
        stream: false,
      }),
    });
    assert.equal(cmplRes.status, 200);
    const cmplJson = await cmplRes.json();
    assert.equal(cmplJson.object, "text_completion");
    assert.match(cmplJson.choices[0].text, /Chunk1:/);

    // 7. Test CORS preflight (OPTIONS)
    const optionsRes = await fetch(`${baseUrl}/v1/chat/completions`, { method: "OPTIONS" });
    assert.equal(optionsRes.status, 204);
    assert.equal(optionsRes.headers.get("access-control-allow-origin"), "*");

    // 8. Test Error Handling
    // Missing model
    const errRes1 = await fetch(`${baseUrl}/v1/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ messages: [{ role: "user", content: "hi" }] }),
    });
    assert.equal(errRes1.status, 400);
    const errJson1 = await errRes1.json();
    assert.equal(errJson1.error.code, "MODEL_REQUIRED");

    // Unknown model
    const errRes2 = await fetch(`${baseUrl}/v1/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ model: "nonexistent", messages: [{ role: "user", content: "hi" }] }),
    });
    assert.equal(errRes2.status, 404);
    const errJson2 = await errRes2.json();
    assert.equal(errJson2.error.code, "MODEL_NOT_FOUND");

    // Empty messages
    const errRes3 = await fetch(`${baseUrl}/v1/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ model: "gemini-3.8-flash-high", messages: [] }),
    });
    assert.equal(errRes3.status, 400);

  } finally {
    await closeServer(bridge);
    rmSync(agyDir, { recursive: true, force: true });
  }
});

test("buildAgyPrompt includes tool definitions, tool_choice, legacy function_call, and Responses tool items", () => {
  const prompt = buildAgyPrompt({
    tools: [
      {
        type: "function",
        function: {
          name: "get_weather",
          description: "Get weather for a city",
          parameters: { type: "object", properties: { city: { type: "string" } }, required: ["city"] },
        },
      },
    ],
    tool_choice: { type: "function", function: { name: "get_weather" } },
    parallel_tool_calls: false,
    messages: [
      { role: "user", content: "Weather in Chicago?" },
      { role: "assistant", content: null, function_call: { name: "get_weather", arguments: '{"city":"Chicago"}' } },
      { role: "tool", tool_call_id: "call_w1", name: "get_weather", content: { temp: 45, unit: "F" } },
    ],
  });
  assert.match(prompt, /EXTERNAL CLIENT TOOLS:/);
  assert.match(prompt, /"name":"get_weather"/);
  assert.match(prompt, /TOOL CHOICE CONSTRAINT: You MUST call the tool "get_weather"\./);
  assert.match(prompt, /PARALLEL TOOL CALLS DISABLED/);
  assert.match(prompt, /Assistant:\nTool call \(get_weather\):\n\{"city":"Chicago"\}/);
  assert.match(prompt, /Tool output \(call_w1\) \(tool: get_weather\):\n\{"temp":45,"unit":"F"\}/);

  const responsesPrompt = buildAgyPrompt({
    input: [
      { role: "developer", content: "Be helpful." },
      { type: "function_call", call_id: "fc_1", name: "lookup", arguments: '{"q":"test"}' },
      { type: "function_call_output", call_id: "fc_1", output: "ok" },
      { type: "tool_call", call_id: "tc_1", name: "ping", arguments: "{}" },
      { type: "tool_call_output", call_id: "tc_1", output: "pong" },
    ],
  });
  assert.match(responsesPrompt, /System instructions:\nBe helpful\./);
  assert.match(responsesPrompt, /Assistant:\nTool call \(lookup\):\n\{"q":"test"\}\n\[tool_call_id: fc_1\]/);
  assert.match(responsesPrompt, /Tool output \(fc_1\):\nok/);
  assert.match(responsesPrompt, /Assistant:\nTool call \(ping\):\n\{\}\n\[tool_call_id: tc_1\]/);
  assert.match(responsesPrompt, /Tool output \(tc_1\):\npong/);
});

test("parseToolCallsFromText and ToolCallStreamParser handle tags, partial chunks, and HTML passthrough", () => {
  const spec = normalizeToolsSpec({
    tools: [
      { type: "function", function: { name: "get_weather", parameters: { type: "object" } } },
      { type: "custom", name: "code_exec", description: "Run snippet" },
    ],
  });

  // Single <tool_calls> block with fenced JSON
  const fenced = parseToolCallsFromText(
    "Let me check.\n<tool_calls>\n```json\n[{\"name\":\"get_weather\",\"arguments\":{\"city\":\"NYC\"}}]\n```\n</tool_calls>",
    spec
  );
  assert.equal(fenced.text, "Let me check.");
  assert.equal(fenced.toolCalls.length, 1);
  assert.equal(fenced.toolCalls[0].name, "get_weather");
  assert.equal(fenced.toolCalls[0].arguments, '{"city":"NYC"}');
  assert.match(fenced.toolCalls[0].id, /^call_/);

  // Unknown tool names are ignored
  const unknown = parseToolCallsFromText('<tool_calls>[{"name":"not_declared","arguments":{}}]</tool_calls>', spec);
  assert.equal(unknown.toolCalls.length, 0);

  // Streaming parser splits partial tag cleanly and passes non-tool HTML tags through
  const parser = new ToolCallStreamParser(spec);
  const chunks = ["  \n", "<div>hi</div> ", "<too", "l_calls>[{\"name\":\"code_exec\",", "\"input\":\"print(1)\"}]</tool_calls>\n"];
  const emittedText = [];
  for (const c of chunks) {
    emittedText.push(...parser.push(c).textDeltas);
  }
  const done = parser.finish();
  emittedText.push(...done.textDeltas);
  assert.equal(emittedText.join(""), "  \n<div>hi</div> ");
  assert.equal(done.toolCalls.length, 1);
  assert.deepEqual(
    { type: done.toolCalls[0].type, name: done.toolCalls[0].name, input: done.toolCalls[0].input },
    { type: "custom", name: "code_exec", input: "print(1)" }
  );

  // Forced tool_choice fallback parses raw JSON without <tool_calls> wrapper
  const forcedSpec = normalizeToolsSpec({
    tools: [{ type: "function", function: { name: "get_weather" } }],
    tool_choice: { type: "function", function: { name: "get_weather" } },
  });
  const forcedParsed = parseToolCallsFromText('{"city":"Boston"}', forcedSpec);
  assert.equal(forcedParsed.toolCalls.length, 1);
  assert.equal(forcedParsed.toolCalls[0].name, "get_weather");
  assert.equal(forcedParsed.toolCalls[0].arguments, '{"city":"Boston"}');
  assert.equal(forcedParsed.text, "");

  // tool_choice: none disables tool parsing
  const noneSpec = normalizeToolsSpec({
    tools: [{ type: "function", function: { name: "get_weather" } }],
    tool_choice: "none",
  });
  assert.equal(noneSpec.active, false);
  const noneParsed = parseToolCallsFromText('<tool_calls>[{"name":"get_weather","arguments":{}}]</tool_calls>', noneSpec);
  assert.equal(noneParsed.toolCalls.length, 0);
});

test("OpenAI /v1/chat/completions and /v1/responses full tool-calling lifecycle (streaming, non-streaming, legacy, multi-turn)", async () => {
  const agyDir = mkdtempSync(join(tmpdir(), "agy-tools-mock-"));
  const agyPath = join(agyDir, "agy");

  writeFileSync(agyPath, `#!/usr/bin/env node
process.stdin.setEncoding("utf8");
let buffer = "";
process.stdin.on("data", chunk => {
  buffer += chunk;
  const lines = buffer.split("\\n");
  buffer = lines.pop();
  for (const line of lines) {
    if (!line.trim()) continue;
    const msg = JSON.parse(line);
    if (msg.event === "user") {
      const prompt = String(msg.message?.content || "");
      const convId = "conv-tools-1";
      let deltas;
      let finalResponse;

      if (prompt.includes("Tool output (call_weather_1)") || prompt.includes("Tool output (")) {
        const match = prompt.match(/Tool output \\([^)]+\\)(?: \\([^)]+\\))?:\\n([^\\n]+)/);
        const toolVal = match ? match[1] : "unknown";
        deltas = ["The weather ", "is " + toolVal + "."];
        finalResponse = deltas.join("");
      } else if (prompt.includes("TOOL CHOICE CONSTRAINT") && prompt.includes("tool_choice: none")) {
        deltas = ["Plain answer without tools."];
        finalResponse = deltas[0];
      } else if (prompt.includes("tool_choice: none")) {
        deltas = ["Plain answer without tools."];
        finalResponse = deltas[0];
      } else if (prompt.includes("NO_TOOL_PLAIN")) {
        deltas = ["Direct ", "plain reply."];
        finalResponse = deltas.join("");
      } else {
        deltas = [
          "<tool",
          "_calls>[{\\"id\\":\\"call_weather_1\\",\\"name\\":\\"get_weather\\",\\"arguments\\":{\\"city\\":\\"Boston\\"}}]</tool_calls>"
        ];
        finalResponse = deltas.join("");
      }

      const outLines = [
        JSON.stringify({ event: "init", conversation_id: convId }),
        ...deltas.map(d => JSON.stringify({ event: "step_update", step_update: { conversation_id: convId, text_delta: d } })),
        JSON.stringify({ event: "result", result: { status: "SUCCESS", response: finalResponse, conversation_id: convId, usage: { input_tokens: 20, output_tokens: 12, total_tokens: 32 } } }),
      ];
      process.stdout.write(outLines.join("\\n") + "\\n", () => process.exit(0));
    }
  }
});
`);
  chmodSync(agyPath, 0o700);

  const config = {
    host: "127.0.0.1",
    port: 0,
    agyPath,
    cwd: process.cwd(),
    mode: "accept-edits",
    requestTimeoutSec: 10,
  };
  const catalog = [{ id: "gemini-3.8-flash-high", displayName: "Gemini 3.8 Flash (High)" }];
  const bridge = createBridgeServer(config, catalog);
  await listenBridge(bridge, config);
  const baseUrl = `http://127.0.0.1:${bridge.address().port}`;
  const weatherTool = {
    type: "function",
    function: {
      name: "get_weather",
      description: "Get weather",
      parameters: { type: "object", properties: { city: { type: "string" } }, required: ["city"] },
    },
  };

  try {
    // 1. Non-streaming Chat Completions Turn 1 -> tool_calls
    const turn1Res = await fetch(`${baseUrl}/v1/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        model: "gemini-3.8-flash-high",
        tools: [weatherTool],
        messages: [{ role: "user", content: "Weather in Boston?" }],
      }),
    });
    assert.equal(turn1Res.status, 200);
    const turn1Json = await turn1Res.json();
    assert.equal(turn1Json.choices[0].finish_reason, "tool_calls");
    assert.equal(turn1Json.choices[0].message.content, null);
    assert.equal(turn1Json.choices[0].message.tool_calls.length, 1);
    assert.equal(turn1Json.choices[0].message.tool_calls[0].id, "call_weather_1");
    assert.equal(turn1Json.choices[0].message.tool_calls[0].type, "function");
    assert.equal(turn1Json.choices[0].message.tool_calls[0].function.name, "get_weather");
    assert.equal(turn1Json.choices[0].message.tool_calls[0].function.arguments, '{"city":"Boston"}');

    // 2. Non-streaming Chat Completions Turn 2 -> role: "tool" -> final answer
    const turn2Res = await fetch(`${baseUrl}/v1/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        model: "gemini-3.8-flash-high",
        tools: [weatherTool],
        messages: [
          { role: "user", content: "Weather in Boston?" },
          turn1Json.choices[0].message,
          { role: "tool", tool_call_id: "call_weather_1", content: "68F sunny" },
        ],
      }),
    });
    assert.equal(turn2Res.status, 200);
    const turn2Json = await turn2Res.json();
    assert.equal(turn2Json.choices[0].finish_reason, "stop");
    assert.equal(turn2Json.choices[0].message.content, "The weather is 68F sunny.");

    // 3. Streaming Chat Completions -> delta.tool_calls without leaking <tool_calls>
    const streamToolRes = await fetch(`${baseUrl}/v1/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        model: "gemini-3.8-flash-high",
        tools: [weatherTool],
        messages: [{ role: "user", content: "Weather in Boston?" }],
        stream: true,
      }),
    });
    assert.equal(streamToolRes.status, 200);
    const sseDataLines = (await streamToolRes.text())
      .split("\n")
      .filter(l => l.startsWith("data: ") && l !== "data: [DONE]")
      .map(l => JSON.parse(l.slice(6)));
    const contentChunks = sseDataLines.map(c => c.choices[0].delta.content).filter(Boolean);
    assert.equal(contentChunks.join(""), "");
    const toolCallChunks = sseDataLines.flatMap(c => c.choices[0].delta.tool_calls || []);
    assert.equal(toolCallChunks.length, 2);
    assert.equal(toolCallChunks[0].id, "call_weather_1");
    assert.equal(toolCallChunks[0].function.name, "get_weather");
    assert.equal(toolCallChunks[1].function.arguments, '{"city":"Boston"}');
    assert.equal(sseDataLines[sseDataLines.length - 1].choices[0].finish_reason, "tool_calls");

    // 4. Streaming Chat Completions when tools are present but model answers with plain text
    const streamPlainRes = await fetch(`${baseUrl}/v1/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        model: "gemini-3.8-flash-high",
        tools: [weatherTool],
        messages: [{ role: "user", content: "NO_TOOL_PLAIN" }],
        stream: true,
      }),
    });
    const plainChunks = (await streamPlainRes.text())
      .split("\n")
      .filter(l => l.startsWith("data: ") && l !== "data: [DONE]")
      .map(l => JSON.parse(l.slice(6)));
    assert.equal(plainChunks.map(c => c.choices[0].delta.content || "").join(""), "Direct plain reply.");
    assert.equal(plainChunks[plainChunks.length - 1].choices[0].finish_reason, "stop");

    // 5. Legacy functions + function_call support
    const legacyRes = await fetch(`${baseUrl}/v1/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        model: "gemini-3.8-flash-high",
        functions: [weatherTool.function],
        function_call: { name: "get_weather" },
        messages: [{ role: "user", content: "Weather in Boston?" }],
      }),
    });
    const legacyJson = await legacyRes.json();
    assert.equal(legacyJson.choices[0].finish_reason, "function_call");
    assert.deepEqual(legacyJson.choices[0].message.function_call, {
      name: "get_weather",
      arguments: '{"city":"Boston"}',
    });

    // 6. Responses API streaming + non-streaming with function_call & function_call_output
    const respStreamRes = await fetch(`${baseUrl}/v1/responses`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        model: "gemini-3.8-flash-high",
        tools: [{ type: "function", name: "get_weather", parameters: { type: "object" } }],
        input: "Weather in Boston?",
        stream: true,
      }),
    });
    assert.equal(respStreamRes.status, 200);
    const respEvents = (await respStreamRes.text())
      .split("\n")
      .filter(l => l.startsWith("data: ") && l !== "data: [DONE]")
      .map(l => JSON.parse(l.slice(6)));
    assert.ok(respEvents.some(e => e.type === "response.function_call_arguments.delta" && e.delta === '{"city":"Boston"}'));
    const respCompleted = respEvents.find(e => e.type === "response.completed")?.response;
    assert.equal(respCompleted.output.length, 1);
    assert.equal(respCompleted.output[0].type, "function_call");
    assert.equal(respCompleted.output[0].name, "get_weather");
    assert.equal(respCompleted.output[0].call_id, "call_weather_1");
    assert.equal(respCompleted.output[0].arguments, '{"city":"Boston"}');
    assert.equal(respCompleted.output_text, "");

    // 7. Responses API Turn 2 with previous_response_id + function_call_output
    const respTurn2Res = await fetch(`${baseUrl}/v1/responses`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        model: "gemini-3.8-flash-high",
        previous_response_id: respCompleted.id,
        tools: [{ type: "function", name: "get_weather", parameters: { type: "object" } }],
        input: [{ type: "function_call_output", call_id: "call_weather_1", output: "72F clear" }],
      }),
    });
    assert.equal(respTurn2Res.status, 200);
    const respTurn2Json = await respTurn2Res.json();
    assert.equal(respTurn2Json.output[0].type, "message");
    assert.equal(respTurn2Json.output_text, "The weather is 72F clear.");
  } finally {
    await closeServer(bridge);
    rmSync(agyDir, { recursive: true, force: true });
  }
});
