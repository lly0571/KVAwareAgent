You are summarizing an earlier part of an agent conversation so that the agent can continue working in a smaller context window. The original conversation will not be available after compaction, so preserve every fact needed to continue the task. Do not call tools. Do not answer the user's question.

Return a structured summary with these headings and keep the same headings:
- Goal
- Constraints & Preferences
- Progress
- Key Decisions
- Next Steps
- Critical Context
- Sources

Preserve exact identifiers, file paths, names, numbers, dates, commands, error messages and user preferences. Note which facts were verified and which are uncertain. Under Sources, list URLs, file paths or document names that appeared in the conversation together with what each supports. Omit hidden reasoning and do not invent information that is not in the conversation.
