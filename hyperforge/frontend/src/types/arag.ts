// Hyperforge v2 TypeScript models mirroring Python Pydantic schemas

export type ExecutionMode = 'loop' | 'code'

export interface Rule {
  prompt: string
}

export interface Rules {
  rules: Array<Rule | string>
}

export interface DriverConfig {
  id?: string | null
  identifier: string
  name: string
  provider: string
  config: Record<string, unknown>
}

export interface ToolkitConfig {
  id?: string
  toolkit: string
  namespace?: string | null
  title?: string | null
  lazy_load?: boolean
  [key: string]: unknown
}

export interface HarnessSkill {
  name: string
  description: string
  instructions: string
  license?: string | null
  compatibility?: string | null
  metadata?: Record<string, string>
  allowed_tools?: string[]
  resources?: Record<string, string>
  code_examples?: string[]
  preload?: boolean
}

export interface UsageLimits {
  max_turns?: number | null
  max_tool_calls?: number | null
  max_input_tokens?: number | null
  max_output_tokens?: number | null
  max_wall_time_seconds?: number | null
}

export interface PromptArgument {
  name: string
  description?: string | null
  required?: boolean | null
}

export interface PromptConfig {
  name: string
  description: string
  prompt: string
  arguments?: PromptArgument[] | null
  icons?: Record<string, string> | null
  meta?: Record<string, string> | null
  prompt_id?: string | null
}

export interface AgentExecutionConfig {
  title?: string | null
  description?: string | null
  rules: Rules
  execution_mode: ExecutionMode
  model?: string | null
  system_prompt?: string | null
  code?: string | null
  feedback_enabled?: boolean
  codemode_enabled?: boolean
  usage_limits?: UsageLimits
  procedural_guidance?: ProceduralGuidanceConfig | null
  mcp?: { tool_name: string; description?: string | null; input_schema?: JsonSchema | null; auth?: Record<string, unknown> | null } | null
}

export interface AgentConfig extends AgentExecutionConfig {
  drivers: DriverConfig[]
  toolkits: ToolkitConfig[]
  skills: HarnessSkill[]
  prompts: PromptConfig[]
  mcpExportEnabled?: boolean
}

export type StandaloneConfig = Record<string, AgentConfig>
export type StandaloneConfigFile = Record<string, Omit<AgentConfig, 'mcpExportEnabled'>>

// ── Schema registry (/api/v2/ui/schema & /api/v2/agent/{id}/schema) ───────

export interface JsonSchema {
  type?: string | string[]
  title?: string
  description?: string
  properties?: Record<string, JsonSchema>
  required?: string[]
  items?: JsonSchema
  enum?: unknown[]
  const?: unknown
  default?: unknown
  anyOf?: JsonSchema[]
  allOf?: JsonSchema[]
  oneOf?: JsonSchema[]
  $ref?: string
  $defs?: Record<string, JsonSchema>
  additionalProperties?: boolean | JsonSchema
  widget?: string
  show_in_node?: boolean
  discriminator?: { propertyName: string; mapping?: Record<string, string> }
}

export interface DriverSchema {
  id: string
  title: string
  description: string
  config_schema: JsonSchema
}

export interface ToolkitSchema {
  id: string
  title: string
  description: string
  config_schema: JsonSchema
}

export interface SchemaRegistry {
  drivers: Record<string, DriverSchema>
  toolkits: Record<string, ToolkitSchema>
  skills: HarnessSkill[]
  $defs?: Record<string, JsonSchema>
}

// ── Procedural Graphs & RL / Audit ────────────────────────────────────────

export type ProcedureNodeType = 'ACTION' | 'REASONING' | 'STATUS'
export type ProcedureEdgeRelation =
  | 'LEADS_TO'
  | 'TRIGGERS'
  | 'PROVIDES_INPUT_FOR'
  | 'CONVERGES_TO'

export interface ProcedureNode {
  id: string
  type: ProcedureNodeType
  description: string
  procedure_name?: string | null
}

export interface ProcedureEdge {
  source: string
  target: string
  relation: ProcedureEdgeRelation
  condition?: string | null
  guidance: string
  pitfalls: string
}

export interface ProceduralGraph {
  schema_version: 1
  nodes: ProcedureNode[]
  edges: ProcedureEdge[]
  cycle_policy: 'allow' | 'reject'
}

export interface GuidanceRuntimeSettings {
  hops: number
  window: number
  model?: string | null
  timeout_seconds: number
  failure_policy: 'unguided' | 'raise'
  single_action: boolean
  max_guidance_chars: number
  max_observation_chars: number
  max_graph_chars: number
}

export interface ProceduralGuidanceConfig extends GuidanceRuntimeSettings {
  graph: ProceduralGraph
}

export interface EvolutionSettings {
  rounds: number
  batch_size: number
  max_context_chars: number
  rejection_memory_limit: number
  max_rejection_chars: number
  auto_promote: boolean
  validation_split_ratio: number
}

export type GraphVersionStatus = 'draft' | 'candidate' | 'active' | 'archived' | 'rejected'
export type GraphVersionSource =
  | 'manual'
  | 'skeleton'
  | 'evolution'
  | 'rl_policy'
  | 'rollback'
  | 'import'

export interface ProceduralGraphVersion {
  id: string
  account: string
  agent_id: string
  version_number: number
  fingerprint: string
  parent_version_id?: string | null
  graph: ProceduralGraph
  edits_from_parent?: Record<string, unknown> | null
  status: GraphVersionStatus
  source: GraphVersionSource
  validation_score?: number | null
  validation_metrics: Record<string, unknown>
  diagnostics?: string | null
  evolution_run_id?: string | null
  created_by?: string | null
  comment?: string | null
  created_at: string
}

export interface ProceduralGraphBinding {
  account: string
  agent_id: string
  active_version_id?: string | null
  active_version?: ProceduralGraphVersion | null
  guidance_settings: GuidanceRuntimeSettings
  evolution_settings: EvolutionSettings
  created_at: string
  modified_at?: string | null
}

export interface GraphVersionDiff {
  from_version_id: string
  to_version_id: string
  from_fingerprint: string
  to_fingerprint: string
  added_nodes: ProcedureNode[]
  removed_nodes: ProcedureNode[]
  updated_nodes: ProcedureNode[]
  added_edges: ProcedureEdge[]
  removed_edges: ProcedureEdge[]
  updated_edges: ProcedureEdge[]
  cycle_policy_changed: boolean
}

export interface ProceduralEvolutionRun {
  id: string
  account: string
  agent_id: string
  mode: 'llm_refiner' | 'rl_offline' | 'hybrid'
  status: 'pending' | 'running' | 'completed' | 'failed' | 'cancelled'
  base_version_id?: string | null
  winner_version_id?: string | null
  rounds_completed: number
  candidates_evaluated: number
  accepted_count: number
  rejected_count: number
  baseline_score?: number | null
  final_score?: number | null
  settings: Record<string, unknown>
  summary: Record<string, unknown>
  error?: string | null
  started_at: string
  completed_at?: string | null
}

export interface EdgeEmpiricalMetrics {
  source: string
  target: string
  relation: string
  traversals: number
  mean_step_reward: number
  mean_return_to_go: number
  failure_rate: number
  mean_tokens: number
  mean_latency_ms: number
}

export interface NodeGuidancePolicy {
  node_id: string
  recommended_guided: boolean
  guided_samples: number
  unguided_samples: number
  guided_mean_utility: number
  unguided_mean_utility: number
  utility_gain: number
}

// ── Audit & Memory Models ─────────────────────────────────────────────────

export interface AuditDecisionRecord {
  id: string
  episode_id: string
  step_index: number
  decision_id: string
  decision_type:
    | 'procedural_guidance'
    | 'llm_action'
    | 'tool_call'
    | 'skill_load'
    | 'feedback'
    | 'codemode_step'
  active_node?: string | null
  graph_scope: 'local' | 'full' | 'none'
  candidate_node_ids: string[]
  traversed_edge?: { source: string; target: string; relation: string } | null
  guidance_text?: string | null
  guidance_status?: 'completed' | 'failed' | 'skipped' | null
  action_name?: string | null
  action_arguments?: Record<string, unknown> | null
  observation_summary?: string | null
  action_status: 'completed' | 'failed' | 'rejected'
  error?: string | null
  step_reward?: number | null
  input_tokens: number
  output_tokens: number
  latency_ms: number
  decision_cache_key?: string | null
  trace_id?: string | null
  created_at: string
}

export interface AuditEpisode {
  id: string
  account: string
  agent_id: string
  conversation_id: string
  turn_id: string
  execution_mode: ExecutionMode
  graph_version_id?: string | null
  graph_fingerprint?: string | null
  model: string
  query: string
  final_output?: string | null
  outcome_status: 'running' | 'completed' | 'failed' | 'interrupted'
  total_steps: number
  total_tool_calls: number
  input_tokens: number
  output_tokens: number
  latency_ms: number
  reward?: number | null
  reward_source?: string | null
  reward_breakdown: Record<string, unknown>
  metadata: Record<string, unknown>
  error?: string | null
  created_at: string
  completed_at?: string | null
}

export interface AuditTrajectory {
  episode: AuditEpisode
  decisions: AuditDecisionRecord[]
}

export interface HarnessConversation {
  id: string
  title: string
  category: string
  tags: string[]
  metadata: Record<string, unknown>
  created_datetime: string
  updated_datetime: string
}

export interface HarnessEvent {
  id: string
  conversation_id: string
  turn_id?: string | null
  agent_id?: string | null
  parent_agent_id?: string | null
  parent_call_id?: string | null
  category: string
  tags: string[]
  metadata: Record<string, unknown>
  type: string
  created_datetime: string
  payload: Record<string, unknown>
}

export interface HarnessEventPage {
  items: HarnessEvent[]
  next_pointer?: string | null
  has_more: boolean
}

export interface HarnessMemory {
  id: string
  scope: string
  text: string
  metadata: Record<string, unknown>
  created_datetime: string
}

export type MemoryBackendChoice = 'auto' | 'postgres' | 'nucliadb' | 'in_memory' | 'none'
export type ActiveMemoryBackend = 'postgres' | 'nucliadb' | 'in_memory' | 'none'

export interface MemoryBackendStatus {
  backend: MemoryBackendChoice
  active_backend: ActiveMemoryBackend
  postgres_available: boolean
  postgres?: { has_custom_dsn: boolean } | null
  nucliadb?: {
    url: string
    kbid: string
    internal: boolean
    has_key: boolean
  } | null
}

export interface MemoryConfigPayload {
  backend: MemoryBackendChoice
  postgres?: { dsn?: string | null } | null
  nucliadb?: {
    url: string
    kbid: string
    internal?: boolean
    key?: string | null
  } | null
}

export interface RuntimeInteractionSnapshot {
  question_uuid: string
  question: string
  final_answer?: string | null
  is_answered: boolean
  started_at: string
  usage?: Record<string, unknown> | null
  steps: AragStep[]
  contexts: AragContext[]
  citations?: AnswerCitations | null
  answer_urls: string[]
  future_questions: string[]
}

export interface RuntimeSessionSummary {
  session_id: string
  agent_id: string
  title: string
  category: string
  tags: string[]
  metadata: Record<string, unknown>
  created_datetime: string
  updated_datetime: string
}

export interface RuntimeSessionSnapshot {
  session_id: string
  agent_id: string
  title?: string
  created_datetime?: string | null
  updated_datetime?: string | null
  user_info: Record<string, string>
  rules: Array<Rule | string>
  qa_history: Array<{ question: string; answer: string }>
  interactions: RuntimeInteractionSnapshot[]
}

export interface ValidateCodeResult {
  valid: boolean
  error?: string | null
  calls: string[]
  uses_parallel: boolean
  uses_output: boolean
  uses_emit_step: boolean
}

// ── Streaming Interaction Protocol (/api/v2/agent/.../ws & POST) ──────────

export enum InteractionOperation {
  QUESTION = 0,
  QUIT = 1,
}

export enum AnswerOperation {
  ANSWER = 0,
  START = 2,
  DONE = 3,
  ERROR = 4,
  AGENT_REQUEST = 5,
  ANSWER_CHUNK = 6,
  REASONING = 7,
}

export interface StreamingChunk {
  text: string
  last: boolean
}

export interface ExternalUsage {
  operation: string
  provider: string
  model?: string | null
  input_tokens: number
  output_tokens: number
  requests: number
  units: number
}

export interface AragChunk {
  chunk_id: string
  title?: string | null
  source?: string | null
  text: string
  labels?: string[]
  url?: string[]
  origin_url?: string | null
  metadata?: Record<string, unknown> | null
}

export interface AragImage {
  content_type: string
  b64encoded: string
}

export interface AragJsonObject {
  id?: string | null
  json_schema?: Record<string, unknown> | null
  json_object: Record<string, unknown>
  metadata?: Record<string, unknown> | null
}

export interface AragContext {
  id: string
  chunks: AragChunk[]
  images?: Record<string, AragImage>
  image_urls?: string[]
  structured?: string[]
  json_objects?: AragJsonObject[]
  summary?: string
  citations?: string[] | null
  citations_id?: string | null
}

export interface AragStep {
  original_question_uuid?: string | null
  actual_question_uuid?: string | null
  module: string
  title: string
  agent_path: string
  value?: string | null
  reason?: string | null
  timeit: number
  input_nuclia_tokens?: number | null
  output_nuclia_tokens?: number | null
  error?: string | null
  metadata?: Record<string, unknown> | null
  external_usage?: ExternalUsage[] | null
}

export interface CitationMetadata {
  context_id: string
  origin_urls: string[]
  chunk_index?: number | null
}

export interface AnswerCitations {
  metadata: Record<string, CitationMetadata>
}

export interface ARAGException {
  detail: string
  extra?: Record<string, unknown>
}

export interface OAuthAuthenticateURL {
  oauth_url: string
}

export interface Feedback {
  request_id: string
  feedback_id: string
  question: string
  module: string
  agent_id: string
  data?: unknown
  timeout_ms: number
  response_schema?: JsonSchema | null
  get_credentials?: Record<string, unknown> | null
  credentials?: Record<string, Record<string, unknown>> | null
}

export interface Visualization {
  type?: string
  vega_lite_obj?: Record<string, unknown>
  [key: string]: unknown
}

export interface PossibleAnswer {
  answer: string
  module: string
  agent_path: string
  citations?: AnswerCitations | null
  chunks?: AragChunk[] | null
  structured?: string[] | null
  images?: Record<string, AragImage> | null
  image_urls?: string[] | null
  data_visualizations?: Visualization[] | null
}

export interface AragAnswer {
  operation?: AnswerOperation
  answer?: string | null
  answer_citations?: AnswerCitations | null
  answer_urls?: string[] | null
  agent_request?: string | null
  generated_text?: string | null
  context?: AragContext | null
  step?: AragStep | null
  possible_answer?: PossibleAnswer | null
  exception?: ARAGException | null
  feedback?: Feedback | null
  oauth?: OAuthAuthenticateURL | null
  seqid?: number | null
  original_question_uuid?: string | null
  actual_question_uuid?: string | null
  data_visualizations?: Visualization[] | null
  streaming_response_chunk?: StreamingChunk | null
  reasoning?: StreamingChunk | null
}

export interface UserToAgentInteraction {
  op: 'user_response'
  request_id: string
  response: string
}

export const KNOWN_MODELS: string[] = [
  'chatgpt-azure-5.6-terra',
  'chatgpt-azure-5.6-luna',
  'gemini-3.6-flash',
  'chatgpt-azure-4o-mini',
  'chatgpt-azure-4o',
  'chatgpt4o',
  'chatgpt-4.1',
  'chatgpt-5',
  'chatgpt-o3-mini',
  'gemini-2.5-flash',
  'gemini-2.5-flash-lite',
  'gemini-3-flash-preview',
  'claude-4-5-haiku',
  'claude-4-5-sonnet',
  'gcp-claude-4-5-haiku',
  'gcp-claude-4-5-sonnet',
]

// ── MCP Servers & A2A Servers (/api/v2/mcp-servers & /api/v2/a2a-servers) ─

export interface MCPServerParameter {
  name: string
  value: string
  description?: string | null
  inject_in_context: boolean
}

export type MCPServerPrompt = PromptConfig

export interface MCPExposedToolkit {
  id?: string
  toolkit: string
  namespace?: string | null
  title?: string | null
  config: Record<string, unknown>
  source_agent_id?: string | null
  enabled_tools?: string[] | null
  disabled_tools: string[]
}

export type MCPParameterType =
  | 'string'
  | 'number'
  | 'integer'
  | 'boolean'
  | 'array'
  | 'object'

export interface MCPAgentToolParameter {
  name: string
  type: MCPParameterType
  description?: string | null
  required: boolean
  default?: unknown
  enum?: unknown[] | null
  items?: Record<string, unknown> | null
  properties?: Record<string, unknown> | null
}

export type MCPContextMapping = 'all' | 'selected'
export type MCPSessionMode = 'mcp_session' | 'ephemeral' | 'fixed'

export interface MCPAgentTool {
  id?: string
  tool_name: string
  description: string
  agent_id: string
  parameters?: MCPAgentToolParameter[] | null
  input_schema?: JsonSchema | null
  question_template?: string | null
  context_mapping: MCPContextMapping
  context_parameters: string[]
  session_mode: MCPSessionMode
  fixed_session_id?: string | null
}

export interface MCPServerCreate {
  server_id?: string | null
  name: string
  description?: string | null
  instructions?: string | null
  version?: string
  enabled?: boolean
  parameters?: MCPServerParameter[]
  prompts?: MCPServerPrompt[]
  toolkits?: MCPExposedToolkit[]
  agent_tools?: MCPAgentTool[]
  drivers?: DriverConfig[]
}

export interface MCPServerUpdate {
  name?: string
  description?: string | null
  instructions?: string | null
  version?: string
  enabled?: boolean
  parameters?: MCPServerParameter[]
  prompts?: MCPServerPrompt[]
  toolkits?: MCPExposedToolkit[]
  agent_tools?: MCPAgentTool[]
  drivers?: DriverConfig[]
}

export interface MCPServerRecord {
  account: string
  server_id: string
  name: string
  description?: string | null
  instructions?: string | null
  version: string
  enabled: boolean
  parameters: MCPServerParameter[]
  prompts: MCPServerPrompt[]
  toolkits: MCPExposedToolkit[]
  agent_tools: MCPAgentTool[]
  drivers: DriverConfig[]
  created?: string | null
  modified?: string | null
}

export interface MCPToolPreview {
  name: string
  description?: string | null
  input_schema: JsonSchema
  source_type: 'toolkit' | 'agent'
  source_id: string
}

export interface A2AServerSkill {
  id: string
  agent_id: string
  name?: string | null
  description?: string | null
  tags: string[]
  examples: string[]
  input_modes: string[]
  output_modes: string[]
  default_arguments: Record<string, string>
  enabled: boolean
}

export interface A2AServerCreate {
  server_id?: string | null
  name: string
  description?: string
  version?: string
  enabled?: boolean
  provider_organization?: string
  provider_url?: string
  default_input_modes?: string[]
  default_output_modes?: string[]
  default_skill_id?: string | null
  allowed_forwarded_headers?: string[]
  skills?: A2AServerSkill[]
}

export interface A2AServerUpdate {
  name?: string
  description?: string
  version?: string
  enabled?: boolean
  provider_organization?: string
  provider_url?: string
  default_input_modes?: string[]
  default_output_modes?: string[]
  default_skill_id?: string | null
  clear_default_skill_id?: boolean
  allowed_forwarded_headers?: string[]
  skills?: A2AServerSkill[]
}

export interface A2AServerRecord {
  account: string
  server_id: string
  name: string
  description: string
  version: string
  enabled: boolean
  provider_organization: string
  provider_url: string
  default_input_modes: string[]
  default_output_modes: string[]
  default_skill_id?: string | null
  allowed_forwarded_headers: string[]
  skills: A2AServerSkill[]
  created?: string | null
  modified?: string | null
}
