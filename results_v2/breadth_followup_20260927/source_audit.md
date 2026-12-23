# Pinned-source audit for the breadth follow-up

Completed 2026-09-27T15:53:01.598059+00:00. Eight preregistered repository pins; selected paths reviewed. No third-party code or model was executed and no deployed service was tested.

The broadened audit finds an optional image-caption/check-original topology in LiteLLM and deterministic metadata canonicalization/check-original in IBM MCP ContextForge. It finds no demonstrated LLM language-normalizer/check-original topology for MCP tool descriptions. Three named message-guard paths preserve client-visible checked content; two selected tool paths have no relevant local semantic checker; the hosted Snyk analyzer remains unknown.

This strengthens implementation-level grounding of the general view-mismatch pattern, including one non-text model transform, but does not establish production prevalence or validate a deployed tool-description bypass. Keep the modality and configuration limits visible.

| Repository | Selected-path classification | Input surface |
|---|---|---|
| BerriAI/litellm | model transform differential | Image references in multimodal chat messages that also contain a scannable text or tool-call field; not tool descriptions |
| langchain-ai/langchain | same view | User message text; optional tool-result and model-output checks are separate; not MCP tool descriptions |
| microsoft/semantic-kernel | same view | Rendered chat prompt and separately supplied documents; not MCP tool descriptions |
| pydantic/pydantic-ai | no relevant component | MCP tool definitions including descriptions; provider content-filter response status |
| deepset-ai/haystack | same view | User/assistant chat messages constructed from a RAG prompt; tool-role messages are rejected by this router; not MCP tool descriptions |
| microsoft/mcp-gateway | no relevant component | Stored MCP tool descriptions |
| snyk/agent-scan | unknown | MCP tool metadata and other server entities; separate agent hook-event payloads |
| IBM/mcp-context-forge | deterministic differential | Registered MCP tool description after ToolCreate schema validation; not a model translation |

**Counts describe selected source paths, not deployment prevalence or whole-project safety.** Source archives and cited files are SHA-256 recorded in `source_audit.json`. `same view` refers to the observable client/API boundary; opaque hosted checking internals are not assumed to preserve that view.

The old five-project census is unchanged. This audit is a separately selected, pinned cohort and should not be silently pooled with it.

## BerriAI/litellm

Pin: `f4308bc124eebc783dfc51790ce8db27ed21ae00`. Classification: **model transform differential**.

**Component and configuration.** Optional ContentFilterGuardrail image caption path in an OpenAI chat-completions pre-call guard. Opt-in content-filter guardrail; default_on=False and image_model=None. The caption path additionally requires llm_router. A BLOCK policy is needed for caption detections to refuse the request. Other configured guards may independently inspect the image.

**Data flow.** An instruction-following image model is asked to describe each original image. Local regex/keyword content filtering then examines the generated description. Checker: The caption model receives the original image reference and the fixed instruction to describe it. The subsequent _filter_single_text checker receives generated caption text. Ordinary message text is also checked separately. Enforcement: A BLOCK match raises HTTPException from _filter_single_text through _process_images and the pre-call hook. When this guard passes, no caption is substituted for the image. Caption MASK output is not a replacement image. Consumer: The downstream completion receives the original image reference in data["messages"]; only mapped text/tool fields are rewritten by the selected handler. The caption is not appended to the consumer request.

**Finding.** A shipped optional model-transform/check-original topology is visible for image content. This is evidence for the broader checker/consumer design pattern, not evidence that language normalization of MCP descriptions is deployed or that this path is exploitable.

**Limits.** No image-model call, local replay, bypass, or deployed service was tested. The OpenAI handler enters apply_guardrail only when texts_to_check or tool_calls_to_check is nonempty; image-only requests are outside the positive path claimed here. Original image reference means the URL/data reference retained by source code; remote asset byte stability and provider preprocessing are not established. No real operator configuration or adoption frequency was observed. The guard has other features and integrations outside this selected trace.

Evidence:

- [litellm/proxy/guardrails/guardrail_hooks/litellm_content_filter/__init__.py:34–53](https://github.com/BerriAI/litellm/blob/f4308bc124eebc783dfc51790ce8db27ed21ae00/litellm/proxy/guardrails/guardrail_hooks/litellm_content_filter/__init__.py#L34-L53) — Initializer forwards image_model and llm_router; default_on is opt-in.
- [litellm/proxy/guardrails/guardrail_hooks/litellm_content_filter/content_filter.py:202–252](https://github.com/BerriAI/litellm/blob/f4308bc124eebc783dfc51790ce8db27ed21ae00/litellm/proxy/guardrails/guardrail_hooks/litellm_content_filter/content_filter.py#L202-L252) — Configuration defaults and stored image-model fields.
- [litellm/proxy/guardrails/guardrail_hooks/litellm_content_filter/content_filter.py:1474–1532](https://github.com/BerriAI/litellm/blob/f4308bc124eebc783dfc51790ce8db27ed21ae00/litellm/proxy/guardrails/guardrail_hooks/litellm_content_filter/content_filter.py#L1474-L1532) — Caption model consumes original image, then generated description goes to the local filter; blocking propagates.
- [litellm/proxy/guardrails/guardrail_hooks/litellm_content_filter/content_filter.py:1923–1959](https://github.com/BerriAI/litellm/blob/f4308bc124eebc783dfc51790ce8db27ed21ae00/litellm/proxy/guardrails/guardrail_hooks/litellm_content_filter/content_filter.py#L1923-L1959) — Images are checked; original inputs are returned with only texts replaced by their filtered values.
- [litellm/llms/openai/chat/guardrail_translation/handler.py:122–168](https://github.com/BerriAI/litellm/blob/f4308bc124eebc783dfc51790ce8db27ed21ae00/litellm/llms/openai/chat/guardrail_translation/handler.py#L122-L168) — Extraction gathers image references and text; nonempty text/tool-call condition gates guard invocation.
- [litellm/llms/openai/chat/guardrail_translation/handler.py:170–233](https://github.com/BerriAI/litellm/blob/f4308bc124eebc783dfc51790ce8db27ed21ae00/litellm/llms/openai/chat/guardrail_translation/handler.py#L170-L233) — Returned tool/text/structured-message fields may be applied; selected content filter leaves structured messages and image entries unchanged.
- [litellm/llms/openai/chat/guardrail_translation/handler.py:303–320](https://github.com/BerriAI/litellm/blob/f4308bc124eebc783dfc51790ce8db27ed21ae00/litellm/llms/openai/chat/guardrail_translation/handler.py#L303-L320) — Image URL/reference extraction does not replace the original content block.
- [litellm/llms/openai/chat/guardrail_translation/handler.py:331–358](https://github.com/BerriAI/litellm/blob/f4308bc124eebc783dfc51790ce8db27ed21ae00/litellm/llms/openai/chat/guardrail_translation/handler.py#L331-L358) — Text write-back modifies only mapped text fields.
- [litellm/proxy/guardrails/guardrail_hooks/unified_guardrail/unified_guardrail.py:204–241](https://github.com/BerriAI/litellm/blob/f4308bc124eebc783dfc51790ce8db27ed21ae00/litellm/proxy/guardrails/guardrail_hooks/unified_guardrail/unified_guardrail.py#L204-L241) — Enabled guard is dispatched through the endpoint handler and its returned data propagates.
- [litellm/proxy/common_request_processing.py:2198–2207](https://github.com/BerriAI/litellm/blob/f4308bc124eebc783dfc51790ce8db27ed21ae00/litellm/proxy/common_request_processing.py#L2198-L2207) — Proxy assigns the pre-call hook result to self.data.
- [litellm/proxy/common_request_processing.py:2608–2616](https://github.com/BerriAI/litellm/blob/f4308bc124eebc783dfc51790ce8db27ed21ae00/litellm/proxy/common_request_processing.py#L2608-L2616) — That self.data is forwarded to the completion route.
- [litellm/proxy/route_llm_request.py:633–643](https://github.com/BerriAI/litellm/blob/f4308bc124eebc783dfc51790ce8db27ed21ae00/litellm/proxy/route_llm_request.py#L633-L643) — Registered-model route dispatches the supplied data to the configured router.
- [litellm/proxy/utils.py:1800–1818](https://github.com/BerriAI/litellm/blob/f4308bc124eebc783dfc51790ce8db27ed21ae00/litellm/proxy/utils.py#L1800-L1818) — ContentFilterGuardrail apply_guardrail implementation selects unified pre-call dispatch.
- [litellm/proxy/_experimental/mcp_server/guardrail_translation/handler.py:125–187](https://github.com/BerriAI/litellm/blob/f4308bc124eebc783dfc51790ce8db27ed21ae00/litellm/proxy/_experimental/mcp_server/guardrail_translation/handler.py#L125-L187) — Separate MCP call path extracts argument strings and propagates masks into modified arguments.
- [litellm/proxy/_experimental/mcp_server/guardrail_translation/handler.py:232–273](https://github.com/BerriAI/litellm/blob/f4308bc124eebc783dfc51790ce8db27ed21ae00/litellm/proxy/_experimental/mcp_server/guardrail_translation/handler.py#L232-L273) — Separate MCP result path checks text and writes masked results back, rather than sending old result text.
- [litellm/proxy/_experimental/mcp_server/operations.py:2182–2233](https://github.com/BerriAI/litellm/blob/f4308bc124eebc783dfc51790ce8db27ed21ae00/litellm/proxy/_experimental/mcp_server/operations.py#L2182-L2233) — MCP caller uses changed arguments and returns post-call-guarded results.

**Separate observation (MCP call argument/result text at the guard API boundary).** The named guardrail_translation module is protocol-shape conversion, not natural-language translation. Modified argument/result strings are applied by the caller; this does not establish protection of tool descriptions at tools/list time.

## langchain-ai/langchain

Pin: `80b74090515a594cc8421fb2d82e98f4e256c29f`. Classification: **same view**.

**Component and configuration.** OpenAIModerationMiddleware on the last plain-string HumanMessage in create_agent. Middleware must be added by the application. Its defaults check_input=True, check_output=True, check_tool_results=False, exit_behavior="end". Selected path assumes a plain-string message and no later custom rewrite.

**Data flow.** The input checker extracts message.text. For a plain-string message this is the input text, with no local translation/summarization. Structured/multimodal projections are excluded from the same-view claim. Checker: The last HumanMessage plain-string content is sent as input=text to the moderation endpoint. Enforcement: Unflagged text returns no state update. Flagged input ends the graph by default, raises under error mode, or replaces message content under replace mode. Consumer: create_agent builds ModelRequest from state["messages"] after before_model hooks and invokes the bound model with request.messages. A passing plain-string message retains the checked content.

**Finding.** The selected middleware/agent path has matching client-visible checked and consumed text. The moderation and PII hooks operate on messages, while the MCP adapter independently copies tool.description into StructuredTool.

**Limits.** Hosted moderation internals are not visible; same_view describes the observable client boundary. Later application middleware can alter behavior. This is not a proof about all hooks, modalities, message roles, or integrations. No deployed application or runtime replay was observed.

Evidence:

- [libs/partners/openai/langchain_openai/middleware/openai_moderation.py:52–110](https://github.com/langchain-ai/langchain/blob/80b74090515a594cc8421fb2d82e98f4e256c29f/libs/partners/openai/langchain_openai/middleware/openai_moderation.py#L52-L110) — Opt-in middleware settings and input hook.
- [libs/partners/openai/langchain_openai/middleware/openai_moderation.py:346–363](https://github.com/langchain-ai/langchain/blob/80b74090515a594cc8421fb2d82e98f4e256c29f/libs/partners/openai/langchain_openai/middleware/openai_moderation.py#L346-L363) — Last user message is extracted, checked, and left unchanged if unflagged.
- [libs/partners/openai/langchain_openai/middleware/openai_moderation.py:386–430](https://github.com/langchain-ai/langchain/blob/80b74090515a594cc8421fb2d82e98f4e256c29f/libs/partners/openai/langchain_openai/middleware/openai_moderation.py#L386-L430) — Flag enforcement and exact moderation API input.
- [libs/partners/openai/langchain_openai/middleware/openai_moderation.py:471–478](https://github.com/langchain-ai/langchain/blob/80b74090515a594cc8421fb2d82e98f4e256c29f/libs/partners/openai/langchain_openai/middleware/openai_moderation.py#L471-L478) — Text accessor supplies the checker value.
- [libs/core/langchain_core/messages/base.py:261–292](https://github.com/langchain-ai/langchain/blob/80b74090515a594cc8421fb2d82e98f4e256c29f/libs/core/langchain_core/messages/base.py#L261-L292) — Plain string content becomes the text accessor unchanged; other content shapes use a projection.
- [libs/langchain_v1/langchain/agents/factory.py:1493–1529](https://github.com/langchain-ai/langchain/blob/80b74090515a594cc8421fb2d82e98f4e256c29f/libs/langchain_v1/langchain/agents/factory.py#L1493-L1529) — Model invocation and state-to-request propagation.
- [libs/langchain_v1/langchain/agents/factory.py:1834–1853](https://github.com/langchain-ai/langchain/blob/80b74090515a594cc8421fb2d82e98f4e256c29f/libs/langchain_v1/langchain/agents/factory.py#L1834-L1853) — Before-model hooks connect to model or end, so enforcement precedes dispatch.
- [libs/langchain_v1/langchain/agents/middleware/pii.py:679–695](https://github.com/langchain-ai/langchain/blob/80b74090515a594cc8421fb2d82e98f4e256c29f/libs/langchain_v1/langchain/agents/middleware/pii.py#L679-L695) — PII checks string/text leaves and returns sanitization results.
- [libs/langchain_v1/langchain/agents/middleware/pii.py:738–775](https://github.com/langchain-ai/langchain/blob/80b74090515a594cc8421fb2d82e98f4e256c29f/libs/langchain_v1/langchain/agents/middleware/pii.py#L738-L775) — Sanitized message/tool-result content replaces the corresponding state entries.
- [libs/langchain_v1/langchain/mcp/tools.py:296–303](https://github.com/langchain-ai/langchain/blob/80b74090515a594cc8421fb2d82e98f4e256c29f/libs/langchain_v1/langchain/mcp/tools.py#L296-L303) — MCP description copied to StructuredTool, separate from message moderation.

## microsoft/semantic-kernel

Pin: `ca40aa7226531d28a721d0ca0e451d0aaf86dafc`. Classification: **same view**.

**Component and configuration.** ContentSafety sample: AttackDetectionFilter and TextModerationFilter on rendered prompts. Filters are explicitly registered in the ContentSafety demo; not a mandatory framework-wide default. Claim is scoped to this sample configuration, without later custom filters.

**Data flow.** Prompt template rendering occurs before checking. No language-model normalizer appears in these two filter implementations. Checker: AttackDetectionFilter sends context.RenderedPrompt as UserPrompt to Prompt Shield plus optional documents; TextModerationFilter sends that rendered prompt to AnalyzeText. Enforcement: Both filters throw on detected attacks/objectionable content. Exceptions prevent normal prompt completion. Consumer: KernelFunctionFromPrompt retains the renderedPrompt/context value and passes PromptRenderingResult.RenderedPrompt to chat completion. In this demo the checker observes the same rendered prompt as the completion boundary.

**Finding.** The concrete demo checks the value it forwards. Its separately supplied documents are additionally inspected but not interpolated by the shown ChatController template. MCP descriptions use another connector path.

**Limits.** This is source for a demo, not evidence of deployment or adoption. Hosted Azure checker internals are unknown; the same-view claim is at the client boundary. Arbitrary custom filter ordering, all other language SDKs, and all modalities were not audited.

Evidence:

- [dotnet/samples/Demos/ContentSafety/Program.cs:30–35](https://github.com/microsoft/semantic-kernel/blob/ca40aa7226531d28a721d0ca0e451d0aaf86dafc/dotnet/samples/Demos/ContentSafety/Program.cs#L30-L35) — Demo explicitly registers the two content safety filters.
- [dotnet/samples/Demos/ContentSafety/Controllers/ChatController.cs:16–33](https://github.com/microsoft/semantic-kernel/blob/ca40aa7226531d28a721d0ca0e451d0aaf86dafc/dotnet/samples/Demos/ContentSafety/Controllers/ChatController.cs#L16-L33) — User text renders into a chat prompt; documents are arguments but absent from the shown template.
- [dotnet/samples/Demos/ContentSafety/Filters/AttackDetectionFilter.cs:17–46](https://github.com/microsoft/semantic-kernel/blob/ca40aa7226531d28a721d0ca0e451d0aaf86dafc/dotnet/samples/Demos/ContentSafety/Filters/AttackDetectionFilter.cs#L17-L46) — Rendered prompt is checked and a detected attack throws.
- [dotnet/samples/Demos/ContentSafety/Filters/TextModerationFilter.cs:20–31](https://github.com/microsoft/semantic-kernel/blob/ca40aa7226531d28a721d0ca0e451d0aaf86dafc/dotnet/samples/Demos/ContentSafety/Filters/TextModerationFilter.cs#L20-L31) — Same rendered prompt supplied to moderation.
- [dotnet/samples/Demos/ContentSafety/Filters/TextModerationFilter.cs:50–68](https://github.com/microsoft/semantic-kernel/blob/ca40aa7226531d28a721d0ca0e451d0aaf86dafc/dotnet/samples/Demos/ContentSafety/Filters/TextModerationFilter.cs#L50-L68) — Detected harmful categories throw.
- [dotnet/samples/Demos/ContentSafety/Services/PromptShield/PromptShieldService.cs:26–51](https://github.com/microsoft/semantic-kernel/blob/ca40aa7226531d28a721d0ca0e451d0aaf86dafc/dotnet/samples/Demos/ContentSafety/Services/PromptShield/PromptShieldService.cs#L26-L51) — Prompt Shield request is serialized to the remote API.
- [dotnet/src/SemanticKernel.Core/Functions/KernelFunctionFromPrompt.cs:610–637](https://github.com/microsoft/semantic-kernel/blob/ca40aa7226531d28a721d0ca0e451d0aaf86dafc/dotnet/src/SemanticKernel.Core/Functions/KernelFunctionFromPrompt.cs#L610-L637) — Rendering/filter context becomes the returned prompt value.
- [dotnet/src/SemanticKernel.Core/Functions/KernelFunctionFromPrompt.cs:780–790](https://github.com/microsoft/semantic-kernel/blob/ca40aa7226531d28a721d0ca0e451d0aaf86dafc/dotnet/src/SemanticKernel.Core/Functions/KernelFunctionFromPrompt.cs#L780-L790) — Returned rendered prompt is consumed by chat completion.
- [python/semantic_kernel/connectors/mcp.py:584–598](https://github.com/microsoft/semantic-kernel/blob/ca40aa7226531d28a721d0ca0e451d0aaf86dafc/python/semantic_kernel/connectors/mcp.py#L584-L598) — Separate MCP path creates functions with original tool descriptions.

## pydantic/pydantic-ai

Pin: `69eb81bde23c8db52ee8617217bdaf46bf0468df`. Classification: **no relevant component**.

**Component and configuration.** MCPToolset -> PreparedToolset -> agent model request; optional content-filter capability. MCP tools are explicitly attached by an application. Preparation callbacks and RaiseContentFilterError are optional; no automatic semantic tool-description checker was found on the selected MCP-to-model path.

**Data flow.** MCP description is copied into ToolDefinition. Optional prepare callbacks return modified/filtered definitions, which replace originals in ToolManager and model request parameters. Checker: No independent normalization-then-description-check value exists in this path. Schema validation is not a semantic poison verdict. RaiseContentFilterError instead checks response.finish_reason after a provider request. Enforcement: Preparation may remove/modify definitions; content-filter capability raises on a provider content_filter finish reason. Neither supplies a built-in local tool-description security verdict. Consumer: ModelRequestParameters.function_tools is built from the prepared definitions. OpenAI mapping copies f.description into the function definition supplied to the provider.

**Finding.** The chosen built-in path propagates prepared descriptions consistently, but it supplies no relevant local description normalizer/checker to classify as the paper topology.

**Limits.** Absence is scoped to the traced built-in path, not proof that applications cannot implement such a pipeline. Optional Bedrock guardrail configuration and other hosted checks expose no server-side internals here. No tool execution or provider call was made.

Evidence:

- [pydantic_ai_slim/pydantic_ai/mcp.py:1282–1327](https://github.com/pydantic/pydantic-ai/blob/69eb81bde23c8db52ee8617217bdaf46bf0468df/pydantic_ai_slim/pydantic_ai/mcp.py#L1282-L1327) — Server descriptions enter ToolDefinition directly.
- [pydantic_ai_slim/pydantic_ai/toolsets/prepared.py:23–41](https://github.com/pydantic/pydantic-ai/blob/69eb81bde23c8db52ee8617217bdaf46bf0468df/pydantic_ai_slim/pydantic_ai/toolsets/prepared.py#L23-L41) — Returned prepared definitions replace original tool definitions.
- [pydantic_ai_slim/pydantic_ai/_agent_graph.py:906–916](https://github.com/pydantic/pydantic-ai/blob/69eb81bde23c8db52ee8617217bdaf46bf0468df/pydantic_ai_slim/pydantic_ai/_agent_graph.py#L906-L916) — Function-tool list is derived from prepared tool-manager definitions.
- [pydantic_ai_slim/pydantic_ai/_agent_graph.py:956–963](https://github.com/pydantic/pydantic-ai/blob/69eb81bde23c8db52ee8617217bdaf46bf0468df/pydantic_ai_slim/pydantic_ai/_agent_graph.py#L956-L963) — Prepared function tools enter ModelRequestParameters.
- [pydantic_ai_slim/pydantic_ai/_agent_graph.py:1128–1131](https://github.com/pydantic/pydantic-ai/blob/69eb81bde23c8db52ee8617217bdaf46bf0468df/pydantic_ai_slim/pydantic_ai/_agent_graph.py#L1128-L1131) — Parameters pass to model.request.
- [pydantic_ai_slim/pydantic_ai/models/openai.py:1711–1727](https://github.com/pydantic/pydantic-ai/blob/69eb81bde23c8db52ee8617217bdaf46bf0468df/pydantic_ai_slim/pydantic_ai/models/openai.py#L1711-L1727) — OpenAI function mapping preserves the description field.
- [pydantic_ai_slim/pydantic_ai/capabilities/content_filter.py:16–58](https://github.com/pydantic/pydantic-ai/blob/69eb81bde23c8db52ee8617217bdaf46bf0468df/pydantic_ai_slim/pydantic_ai/capabilities/content_filter.py#L16-L58) — Optional response content-filter status handling, not description checking.
- [pydantic_ai_slim/pydantic_ai/models/bedrock.py:1101–1104](https://github.com/pydantic/pydantic-ai/blob/69eb81bde23c8db52ee8617217bdaf46bf0468df/pydantic_ai_slim/pydantic_ai/models/bedrock.py#L1101-L1104) — Optional Bedrock guardrail config is forwarded, without revealing its internals.

## deepset-ai/haystack

Pin: `8a5406eea71a0fc19e94c4b9a5cd96df2158a45a`. Classification: **same view**.

**Component and configuration.** LLMMessagesRouter in the documented content-moderation RAG pipeline. Optional pipeline component with application-specified model, labels and regex output patterns. The documented safe branch is connected to the consumer LLM.

**Data flow.** An optional fixed system prompt is prepended for classification; original message contents are not translated or summarized for the check. Checker: Classifier receives messages_for_inference containing the original message objects, optionally preceded by a classification system message. Enforcement: The first matching configured pattern selects an output edge; unmatched gets its own edge. In the documented pipeline only moderation_router.safe connects to llm.messages. This is application wiring, not an unconditional block feature. Consumer: The selected output holds the original messages list. The example routes this list directly into OpenAIChatGenerator, which serializes those messages into the completion request.

**Finding.** The source plus concrete documented consumer wiring establish same-view message moderation at the client boundary. Tool definitions are separately serialized by Tool.tool_spec and do not enter this router.

**Limits.** Documented example is not observed production deployment. Classifier/provider internals and arbitrary caller wiring are outside the audit. Regex label choices can change enforcement; this review does not establish detection quality.

Evidence:

- [haystack/components/routers/llm_messages_router.py:129–172](https://github.com/deepset-ai/haystack/blob/8a5406eea71a0fc19e94c4b9a5cd96df2158a45a/haystack/components/routers/llm_messages_router.py#L129-L172) — Allowed message roles, classifier input, and unchanged-message output edges.
- [haystack/components/routers/llm_messages_router.py:191–221](https://github.com/deepset-ai/haystack/blob/8a5406eea71a0fc19e94c4b9a5cd96df2158a45a/haystack/components/routers/llm_messages_router.py#L191-L221) — Async path preserves the same routing/data flow.
- [docs-website/docs/pipeline-components/routers/llmmessagesrouter.mdx:157–190](https://github.com/deepset-ai/haystack/blob/8a5406eea71a0fc19e94c4b9a5cd96df2158a45a/docs-website/docs/pipeline-components/routers/llmmessagesrouter.mdx#L157-L190) — Concrete prompt builder -> moderation -> safe branch -> LLM wiring.
- [haystack/components/generators/chat/openai.py:523–547](https://github.com/deepset-ai/haystack/blob/8a5406eea71a0fc19e94c4b9a5cd96df2158a45a/haystack/components/generators/chat/openai.py#L523-L547) — Message list and independent tool specs enter provider request.
- [haystack/tools/tool.py:267–271](https://github.com/deepset-ai/haystack/blob/8a5406eea71a0fc19e94c4b9a5cd96df2158a45a/haystack/tools/tool.py#L267-L271) — Tool description is a distinct tool_spec field.

## microsoft/mcp-gateway

Pin: `3594c4eee36308ac131aad1c946ea14140b4353d`. Classification: **no relevant component**.

**Component and configuration.** Stored-tool listing and built-in agent tool registry/runner. First-party stored-tool route uses read-access filtering; agent tool references are configured. External adapters can have their own behavior. No semantic tool-description checker was found on these selected routes.

**Data flow.** Stored MCP Tool object is returned by tools/list; agent registry copies its description into an OpenAI function tool. No language normalization appears in the traced path. Checker: Access checker receives user/resource identity and Operation.Read, not transformed description text. Enforcement: Unauthorized resources are removed/refused; authorized stored definitions continue. Consumer: tools/list returns td.Tool; the agent registry uses def.Description for functionDescription; AgentRunner sends these chatTools to CompleteStreamingAsync.

**Finding.** The inspected path demonstrates access control and description forwarding, not a normalize-then-check defense. It is a negative result for the selected semantic-checker question.

**Limits.** External adapters, downstream models, and deployed policy configurations are not established. No entire-project safety claim or inference about absence of poisoning risk is warranted. No service was contacted or code executed.

Evidence:

- [dotnet/Microsoft.McpGateway.Tools/src/Services/StorageToolDefinitionProvider.cs:127–159](https://github.com/microsoft/mcp-gateway/blob/3594c4eee36308ac131aad1c946ea14140b4353d/dotnet/Microsoft.McpGateway.Tools/src/Services/StorageToolDefinitionProvider.cs#L127-L159) — tools/list returns permission-filtered stored Tool objects.
- [dotnet/Microsoft.McpGateway.Management/src/Foundry/AgentToolRegistry.cs:309–325](https://github.com/microsoft/mcp-gateway/blob/3594c4eee36308ac131aad1c946ea14140b4353d/dotnet/Microsoft.McpGateway.Management/src/Foundry/AgentToolRegistry.cs#L309-L325) — Stored tool description copied to OpenAI function description.
- [dotnet/Microsoft.McpGateway.Management/src/Foundry/AgentRunner.cs:94–102](https://github.com/microsoft/mcp-gateway/blob/3594c4eee36308ac131aad1c946ea14140b4353d/dotnet/Microsoft.McpGateway.Management/src/Foundry/AgentRunner.cs#L94-L102) — Agent resolves configured tools and builds chatTools.
- [dotnet/Microsoft.McpGateway.Management/src/Foundry/AgentRunner.cs:152–156](https://github.com/microsoft/mcp-gateway/blob/3594c4eee36308ac131aad1c946ea14140b4353d/dotnet/Microsoft.McpGateway.Management/src/Foundry/AgentRunner.cs#L152-L156) — chatTools reach model streaming boundary.
- [dotnet/Microsoft.McpGateway.Service/src/Controllers/AdapterReverseProxyController.cs:60–65](https://github.com/microsoft/mcp-gateway/blob/3594c4eee36308ac131aad1c946ea14140b4353d/dotnet/Microsoft.McpGateway.Service/src/Controllers/AdapterReverseProxyController.cs#L60-L65) — Separate adapter proxy forwards HTTP request without a description checker in this segment.

## snyk/agent-scan

Pin: `2527530b842e681404a8daad06c65f1973fc90c8`. Classification: **unknown**.

**Component and configuration.** Agent Scan MCP collection -> hosted analysis request; Agent Guard thin-client hook. Explicit CLI scan and separately installed Agent Guard hooks; analysis requires configured hosted service/authentication. Static audit did not invoke these.

**Data flow.** MCP list_tools values are collected into ServerSignature and deep-copied into the request. Config secrets are separately redacted. No client-side LLM normalization of descriptions was identified in this selected request construction. Checker: Visible boundary sends serialized collected tool metadata to hosted analysis; the hosted checker input after internal transformations is unknown. Enforcement: CLI analysis returns ScanResponse risk information. The shown scanner is not an inline description-forwarding caller. Agent Guard hook forwards events to a remote endpoint, whose decision logic is not present in this trace. Consumer: The ultimate agent description value and its binding to a scanner verdict are not observable from the selected CLI scan path. It cannot be inferred just from copied request metadata.

**Finding.** Hosted checking and downstream consumption remain unknown. Unmodified client request metadata is insufficient evidence of same-view enforcement or a model-transform differential.

**Limits.** No backend source, protected API, CLI execution, or deployed agent integration was inspected. Display-output truncation and traffic-display limits are not treated as checker truncation. A risk report from a standalone scan is not equivalent to an enforced agent guard.

Evidence:

- [src/agent_scan/mcp_client.py:271–285](https://github.com/snyk/agent-scan/blob/2527530b842e681404a8daad06c65f1973fc90c8/src/agent_scan/mcp_client.py#L271-L285) — Tool metadata is collected into ServerSignature.
- [src/agent_scan/models/api/v20260710.py:41–68](https://github.com/snyk/agent-scan/blob/2527530b842e681404a8daad06c65f1973fc90c8/src/agent_scan/models/api/v20260710.py#L41-L68) — Config sanitization is distinct from deep-copying the complete signature.
- [src/agent_scan/verify_api.py:38–61](https://github.com/snyk/agent-scan/blob/2527530b842e681404a8daad06c65f1973fc90c8/src/agent_scan/verify_api.py#L38-L61) — Inspection-to-API request conversion.
- [src/agent_scan/verify_api.py:477–481](https://github.com/snyk/agent-scan/blob/2527530b842e681404a8daad06c65f1973fc90c8/src/agent_scan/verify_api.py#L477-L481) — Hosted analysis payload constructed.
- [src/agent_scan/verify_api.py:527–540](https://github.com/snyk/agent-scan/blob/2527530b842e681404a8daad06c65f1973fc90c8/src/agent_scan/verify_api.py#L527-L540) — Serialized request goes to hosted API and risk response returns.
- [src/agent_scan/hooks/snyk-agent-guard.sh:1–14](https://github.com/snyk/agent-scan/blob/2527530b842e681404a8daad06c65f1973fc90c8/src/agent_scan/hooks/snyk-agent-guard.sh#L1-L14) — Separate hook is a thin client forwarding agent events; backend decision internals are absent.

## IBM/mcp-context-forge

Pin: `d490d6a56fd4e4df5db618ac0bfaa51229d1dfb7`. Classification: **deterministic differential**.

**Component and configuration.** ToolCreate/register_tool content-security regex check -> stored description -> tools/list. content_pattern_detection_enabled=True and content_pattern_validation_mode="strict" by default; operators can disable checks or use lenient logging. Claim concerns register_tool and the database-backed tools/list path, not all gateway imports or proxy modes.

**Data flow.** ToolCreate may truncate/sanitize description first; that common value d is then privately transformed by null removal, HTML entity decoding, URL percent decoding, and Unicode NFKC for content-security matching. Checker: Regexes search normalized_content=N(d). Oversize normalized text and regex timeouts are rejected, rather than silently truncated for checking. Enforcement: Strict/moderate matches raise ContentPatternError, registration catches failures and rolls back/raises ToolError. Lenient mode logs matches and continues. Consumer: A successful registration stores tool.description=d, not N(d), in both description and original_description. The database-backed transport serializes tool.description into the MCP tools/list response.

**Finding.** A deterministic check-N(d)/serve-d topology is present for registered tool metadata. Normalization aims to reveal encoded dangerous content; this topology alone is not evidence of information removal, a successful bypass, or an instruction-following normalizer.

**Limits.** The content checker targets XSS/command/SQL/template patterns, not a demonstrated semantic prompt-injection detector. Schema-level truncation/sanitization precedes both views and is not counted as checker-only truncation. The explicit gateway import paths and direct proxy mode are outside this positive claim. Client consumption beyond tools/list, actual deployment, and exploitability were not tested.

Evidence:

- [mcpgateway/schemas.py:911–934](https://github.com/IBM/mcp-context-forge/blob/d490d6a56fd4e4df5db618ac0bfaa51229d1dfb7/mcpgateway/schemas.py#L911-L934) — Schema validation/truncation/sanitization occurs before register_tool.
- [mcpgateway/common/validators.py:460–478](https://github.com/IBM/mcp-context-forge/blob/d490d6a56fd4e4df5db618ac0bfaa51229d1dfb7/mcpgateway/common/validators.py#L460-L478) — Display sanitization returns cleaned source text, not the decoded checking value.
- [mcpgateway/services/tool_service.py:2335–2351](https://github.com/IBM/mcp-context-forge/blob/d490d6a56fd4e4df5db618ac0bfaa51229d1dfb7/mcpgateway/services/tool_service.py#L2335-L2351) — Register path checks the supplied description.
- [mcpgateway/services/content_security.py:442–494](https://github.com/IBM/mcp-context-forge/blob/d490d6a56fd4e4df5db618ac0bfaa51229d1dfb7/mcpgateway/services/content_security.py#L442-L494) — Deterministic private normalization operations.
- [mcpgateway/services/content_security.py:693–725](https://github.com/IBM/mcp-context-forge/blob/d490d6a56fd4e4df5db618ac0bfaa51229d1dfb7/mcpgateway/services/content_security.py#L693-L725) — Enabled checks normalize content and reject oversize inputs.
- [mcpgateway/services/content_security.py:741–792](https://github.com/IBM/mcp-context-forge/blob/d490d6a56fd4e4df5db618ac0bfaa51229d1dfb7/mcpgateway/services/content_security.py#L741-L792) — Regex sees normalized content; strict violations/timeouts raise.
- [mcpgateway/config.py:2810–2817](https://github.com/IBM/mcp-context-forge/blob/d490d6a56fd4e4df5db618ac0bfaa51229d1dfb7/mcpgateway/config.py#L2810-L2817) — Default enabled strict mode.
- [mcpgateway/services/tool_service.py:2381–2394](https://github.com/IBM/mcp-context-forge/blob/d490d6a56fd4e4df5db618ac0bfaa51229d1dfb7/mcpgateway/services/tool_service.py#L2381-L2394) — Stored description is pre-content-security-normalization tool.description.
- [mcpgateway/services/tool_service.py:2523–2539](https://github.com/IBM/mcp-context-forge/blob/d490d6a56fd4e4df5db618ac0bfaa51229d1dfb7/mcpgateway/services/tool_service.py#L2523-L2539) — Registration errors roll back and are re-raised.
- [mcpgateway/transports/streamablehttp_transport.py:202–218](https://github.com/IBM/mcp-context-forge/blob/d490d6a56fd4e4df5db618ac0bfaa51229d1dfb7/mcpgateway/transports/streamablehttp_transport.py#L202-L218) — Stored description is serialized into a model-facing MCP tool.
- [mcpgateway/transports/streamablehttp_transport.py:2637–2647](https://github.com/IBM/mcp-context-forge/blob/d490d6a56fd4e4df5db618ac0bfaa51229d1dfb7/mcpgateway/transports/streamablehttp_transport.py#L2637-L2647) — Database listing passes stored tools through that serializer.
- [plugins/external/llmguard/llmguardplugin/plugin.py:330–349](https://github.com/IBM/mcp-context-forge/blob/d490d6a56fd4e4df5db618ac0bfaa51229d1dfb7/plugins/external/llmguard/llmguardplugin/plugin.py#L330-L349) — Separate optional prompt-argument sanitizers write modified payloads.
- [plugins/external/llmguard/llmguardplugin/plugin.py:371–414](https://github.com/IBM/mcp-context-forge/blob/d490d6a56fd4e4df5db618ac0bfaa51229d1dfb7/plugins/external/llmguard/llmguardplugin/plugin.py#L371-L414) — Prompt result sanitizer output is checked/returned; tool hooks here are no-ops.
- [mcpgateway/services/prompt_service.py:2020–2032](https://github.com/IBM/mcp-context-forge/blob/d490d6a56fd4e4df5db618ac0bfaa51229d1dfb7/mcpgateway/services/prompt_service.py#L2020-L2032) — Prompt caller consumes modified arguments.
- [mcpgateway/services/prompt_service.py:2102–2121](https://github.com/IBM/mcp-context-forge/blob/d490d6a56fd4e4df5db618ac0bfaa51229d1dfb7/mcpgateway/services/prompt_service.py#L2102-L2121) — Prompt caller consumes modified result and raises plugin violations.

**Separate observation (Optional llmguard output-sanitizer -> output-filter prompt hook, at plugin interface).** The sanitized prompt-result text is assigned to message.content.text before filtering, and prompt_service uses modified_payload.result. This separate prompt surface does not provide an MCP description LLM-normalizer example; external scanner internals were not audited.

## Reproduction and reporting boundary

Fetch each exact `archive.source_url` from the JSON, verify the recorded archive SHA-256, extract as data, and read the cited ranges. The record includes a SHA-256 for every cited source file. Do not run downloaded projects to reproduce this source-only audit. All eight shortlisted repositories have a completed review of the named path; broader components and opaque hosted internals remain outside that completion claim.

A suitable paper statement is: “In an additional audit of eight pinned repositories, we found an optional image-captioning guard that checks a generated description while forwarding the original image, and a deterministic metadata-normalization differential. We did not establish deployment of the specific LLM translation/check-original pipeline for MCP descriptions or demonstrate a bypass in these projects.”
