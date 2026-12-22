# Function Calling and Tool Use Implementation

<cite>
**Referenced Files in This Document**
- [AI_Agent_With _DirectAPI.ipynb](file://AI_Agent_With _DirectAPI.ipynb)
- [README.md](file://README.md)
</cite>

## Table of Contents
1. [Introduction](#introduction)
2. [Project Structure](#project-structure)
3. [Core Components](#core-components)
4. [Architecture Overview](#architecture-overview)
5. [Detailed Component Analysis](#detailed-component-analysis)
6. [Dependency Analysis](#dependency-analysis)
7. [Performance Considerations](#performance-considerations)
8. [Troubleshooting Guide](#troubleshooting-guide)
9. [Conclusion](#conclusion)

## Introduction
This document explains how to implement function calling (tool use) using the native API approach in this project. It covers:
- Defining tool schemas for OpenRouter-compatible function calling
- Parameter validation and safe execution
- Tool registration and mapping
- The two-step API call pattern: first ask the model whether tools are needed, then execute functions and get a final response
- Built-in tools: calculate, get_current_time, text_uppercase, text_word_count
- The chat_with_functions handler that manages conversation history, tool execution, and error handling
- Model compatibility issues with free models and fallback strategies

## Project Structure
The function calling implementation is contained within the native API notebook. Key elements include:
- Tool definitions and JSON schemas
- A registry mapping function names to implementations
- The chat_with_functions handler orchestrating the two-step API flow
- Example queries demonstrating each built-in tool

```mermaid
graph TB
A["Notebook: AI_Agent_With _DirectAPI.ipynb"] --> B["Tool Schemas (tools list)"]
A --> C["Function Implementations"]
A --> D["Registry: available_functions"]
A --> E["Handler: chat_with_functions"]
E --> F["OpenRouter Chat Completions API"]
F --> G["Model Response"]
G --> H{"Has tool_calls?"}
H --> |Yes| I["Execute Functions"]
I --> J["Append tool results to messages"]
J --> K["Second API Call for Final Response"]
H --> |No| L["Return Direct Response"]
```

**Diagram sources**
- [AI_Agent_With _DirectAPI.ipynb:150-460](file://AI_Agent_With _DirectAPI.ipynb#L150-L460)

**Section sources**
- [AI_Agent_With _DirectAPI.ipynb:150-460](file://AI_Agent_With _DirectAPI.ipynb#L150-L460)

## Core Components
- Tool Schemas: JSON structures describing each function’s name, description, parameters, and required fields. These are sent to the model via the tools parameter.
- Function Implementations: Python functions implementing the actual logic for each tool.
- Registry: A dictionary mapping function names to their implementations for lookup during execution.
- Handler: chat_with_functions manages conversation history, performs the first API call to decide if tools are needed, executes any requested functions, appends results, and performs a second API call to generate the final response.

Key responsibilities:
- Define clear, OpenRouter-compatible schemas for each tool
- Validate and safely evaluate inputs (especially for calculate)
- Maintain conversation context across calls
- Handle errors gracefully, including unsupported function calling by certain models

**Section sources**
- [AI_Agent_With _DirectAPI.ipynb:150-460](file://AI_Agent_With _DirectAPI.ipynb#L150-L460)

## Architecture Overview
The native API approach uses a two-step pattern:
1. First API call: Send user message plus tool schemas; the model decides whether to call tools.
2. If tool_calls are present: Execute functions, append tool results to conversation, and make a second API call to produce the final answer.
3. If no tool_calls: Return the assistant’s direct content.

```mermaid
sequenceDiagram
participant User as "User"
participant Handler as "chat_with_functions"
participant API as "OpenRouter API"
participant Tools as "available_functions"
User->>Handler : "user_message"
Handler->>API : "POST /chat/completions (messages + tools)"
API-->>Handler : "assistant_message (may include tool_calls)"
alt Has tool_calls
Handler->>Tools : "execute function(name, args)"
Tools-->>Handler : "function_result"
Handler->>API : "POST /chat/completions (messages + tool results)"
API-->>Handler : "final_response"
Handler-->>User : "final_response"
else No tool_calls
Handler-->>User : "assistant_message.content"
end
```

**Diagram sources**
- [AI_Agent_With _DirectAPI.ipynb:305-398](file://AI_Agent_With _DirectAPI.ipynb#L305-L398)

## Detailed Component Analysis

### Tool Schemas and Registration
- Each tool is described by a schema object with type "function", containing name, description, and parameters.
- Parameters follow JSON Schema conventions: type, properties, and required arrays.
- The tools array is included in every request so the model knows what it can call.
- A registry maps function names to Python implementations for runtime dispatch.

Examples of schemas:
- calculate: requires expression string
- get_current_time: no parameters
- text_uppercase: requires text string
- text_word_count: requires text string

Registration:
- available_functions maps "calculate", "get_current_time", "text_uppercase", "text_word_count" to their implementations.

**Section sources**
- [AI_Agent_With _DirectAPI.ipynb:170-301](file://AI_Agent_With _DirectAPI.ipynb#L170-L301)

### Built-in Tools: Schemas and Implementations
- calculate(expression): Safely evaluates mathematical expressions using a restricted set of math functions and built-ins. Returns formatted result or error message.
- get_current_time(): Returns current date/time as a formatted string.
- text_uppercase(text): Converts input text to uppercase.
- text_word_count(text): Counts words by splitting on whitespace and returns a formatted count.

Parameter validation:
- Schemas enforce required parameters (e.g., expression for calculate, text for text_uppercase/text_word_count).
- calculate includes try/except to catch invalid expressions and return an error string instead of raising exceptions.

**Section sources**
- [AI_Agent_With _DirectAPI.ipynb:170-223](file://AI_Agent_With _DirectAPI.ipynb#L170-L223)
- [AI_Agent_With _DirectAPI.ipynb:237-301](file://AI_Agent_With _DirectAPI.ipynb#L237-L301)

### Two-Step API Call Pattern
First call:
- Sends messages and tools to the model.
- Uses tool_choice "auto" to let the model decide when to call tools.
- Includes temperature and max_tokens settings.

Decision:
- If assistant_message contains tool_calls, proceed to execute functions.
- Otherwise, return assistant_message.content directly.

Execution:
- For each tool_call, parse function name and arguments.
- Look up function in available_functions and execute with provided arguments.
- Append tool result as a message with role "tool", including tool_call_id and name.

Second call:
- Resend updated messages (including tool results) to the model to generate the final response.
- Append assistant content to messages and return it.

Error handling:
- Detects non-OK responses and provides helpful guidance if errors mention function/tool support.
- Suggests switching to a different model if function calling is not supported.

```mermaid
flowchart TD
Start(["Start chat_with_functions"]) --> AddUser["Append user message to messages"]
AddUser --> FirstCall["POST /chat/completions with tools"]
FirstCall --> CheckOK{"Response OK?"}
CheckOK --> |No| HandleErr["Build error message<br/>suggest model switch"]
HandleErr --> End(["Return error and messages"])
CheckOK --> |Yes| Parse["Extract assistant_message"]
Parse --> HasTools{"Has tool_calls?"}
HasTools --> |No| ReturnDirect["Return assistant_message.content"]
ReturnDirect --> End
HasTools --> |Yes| LoopTools["For each tool_call:<br/>parse name & args"]
LoopTools --> ExecFunc["Execute function from registry"]
ExecFunc --> AppendTool["Append tool result as 'tool' message"]
AppendTool --> SecondCall["POST /chat/completions with tool results"]
SecondCall --> ReturnFinal["Return final assistant content"]
ReturnFinal --> End
```

**Diagram sources**
- [AI_Agent_With _DirectAPI.ipynb:305-398](file://AI_Agent_With _DirectAPI.ipynb#L305-L398)

**Section sources**
- [AI_Agent_With _DirectAPI.ipynb:305-398](file://AI_Agent_With _DirectAPI.ipynb#L305-L398)

### chat_with_functions Handler
Responsibilities:
- Manage conversation history by copying and appending messages
- Perform the first API call with tools
- Inspect assistant_message for tool_calls
- Execute functions and append tool results
- Perform the second API call to obtain the final response
- Handle errors and provide actionable feedback

Conversation management:
- Accepts optional conversation_history; copies it to avoid mutation
- Appends user message, assistant message, and tool results appropriately

Error handling:
- Checks response.ok and inspects error text for function/tool-related issues
- Provides suggestions to switch models if function calling is unsupported

**Section sources**
- [AI_Agent_With _DirectAPI.ipynb:305-398](file://AI_Agent_With _DirectAPI.ipynb#L305-L398)

### Model Compatibility and Fallback Strategies
- Some free models may have limited or no function calling support.
- The code sets a default MODEL and comments alternative free models to try.
- Error detection suggests switching to a different model when function/tool errors occur.
- Recommended fallback models mentioned in documentation include openai/gpt-oss-20b:free and google/gemini-2.5-flash.

Practical tips:
- If you encounter function calling errors, change MODEL to another free model known to support tools.
- Keep tools and schemas consistent across both API calls.
- Ensure your API key is valid and headers are correct.

**Section sources**
- [AI_Agent_With _DirectAPI.ipynb:158-166](file://AI_Agent_With _DirectAPI.ipynb#L158-L166)
- [AI_Agent_With _DirectAPI.ipynb:329-338](file://AI_Agent_With _DirectAPI.ipynb#L329-L338)
- [README.md:442-448](file://README.md#L442-L448)

## Dependency Analysis
- External dependencies used in the notebook:
  - requests: HTTP client for OpenRouter API
  - json: Parsing tool call arguments
  - datetime: Current time retrieval
  - math: Safe evaluation of mathematical expressions
  - dotenv: Loading environment variables for API keys
- Internal dependencies:
  - tools list defines schemas
  - available_functions registry maps names to implementations
  - chat_with_functions orchestrates the flow

```mermaid
graph LR
Notebook["AI_Agent_With _DirectAPI.ipynb"] --> Requests["requests"]
Notebook --> JSON["json"]
Notebook --> Datetime["datetime"]
Notebook --> Math["math"]
Notebook --> Dotenv["dotenv"]
Notebook --> Tools["tools (schemas)"]
Notebook --> Registry["available_functions"]
Notebook --> Handler["chat_with_functions"]
Handler --> API["OpenRouter API"]
```

**Diagram sources**
- [AI_Agent_With _DirectAPI.ipynb:150-166](file://AI_Agent_With _DirectAPI.ipynb#L150-L166)
- [AI_Agent_With _DirectAPI.ipynb:170-301](file://AI_Agent_With _DirectAPI.ipynb#L170-L301)
- [AI_Agent_With _DirectAPI.ipynb:305-398](file://AI_Agent_With _DirectAPI.ipynb#L305-L398)

**Section sources**
- [AI_Agent_With _DirectAPI.ipynb:150-166](file://AI_Agent_With _DirectAPI.ipynb#L150-L166)

## Performance Considerations
- Minimize unnecessary API calls by reusing conversation history and only invoking the second call when tool_calls are present.
- Keep tool schemas concise and precise to reduce token usage and improve model decision accuracy.
- Use low temperature (e.g., 0.2) for deterministic tool selection.
- Limit max_tokens to control response length and cost.
- Prefer simple parameter types (strings) where possible to reduce parsing overhead.

[No sources needed since this section provides general guidance]

## Troubleshooting Guide
Common issues and resolutions:
- Function calling errors:
  - Cause: Model does not support function calling or schema mismatch.
  - Resolution: Switch to a different free model (e.g., openai/gpt-oss-20b:free), verify schemas match function signatures, ensure tool_choice is "auto".
- Invalid expressions in calculate:
  - Cause: Malformed or unsafe expression.
  - Resolution: The function catches exceptions and returns an error string; validate expressions before sending.
- Missing parameters:
  - Cause: Omitted required parameters in tool calls.
  - Resolution: Ensure schemas specify required fields and pass them correctly.
- API key or network errors:
  - Cause: Invalid OPENROUTER_API_KEY or connectivity issues.
  - Resolution: Verify .env configuration and network access.

**Section sources**
- [AI_Agent_With _DirectAPI.ipynb:329-338](file://AI_Agent_With _DirectAPI.ipynb#L329-L338)
- [README.md:442-448](file://README.md#L442-L448)

## Conclusion
This native API approach demonstrates a robust pattern for function calling:
- Define clear, OpenRouter-compatible tool schemas
- Register functions and map names to implementations
- Use a two-step API call pattern to decide and execute tools
- Maintain conversation context and handle errors gracefully
- Account for model compatibility by providing fallback strategies

By following these practices, you can extend the system with additional tools and integrate them seamlessly into conversational flows.