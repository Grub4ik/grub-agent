# Hybrid memory verification

Checks use Gemma `gemma4:12b`, the normal Grub agent prompt, only the registered `memory_update` tool, and disposable synthetic profiles. No personal profile or external service is involved. External Python socket connections were denied; local Ollama remained accessible. These observations are a small behavioural sample, not guarantees of LLM classification accuracy.

| Scenario | Observed final result |
|---|---|
| Explicit remember request | One tool call; profile updated; pending count retained. Whole agent turn: 16.59 s. |
| Important project without remember request | One proactive tool call; project saved; pending count retained. Whole turn: 12.16 s. |
| Ordinary information question | One unnecessary tool call, but NO_CHANGE; profile unchanged. Whole turn: 2.60 s. |
| Automatic analysis after ten messages | Batch consumed; long-term weather-station goal retained, repeated electricity questions not saved as an interest. |
| Repeated saved fact | No tool call, unchanged profile, one printer entry. |
| Correction of obsolete fact | New printer present, old printer absent. |
| New agent after restart | Profile loaded and correct current printer used in the answer. |
| Background snapshot overlaps tool update | Background worker finished; newer tool profile preserved; unprocessed buffer retained for later analysis. |

Initial tests revealed a deletion-intent guard that also blocked valid corrections and an invalid maintenance response. The final implementation distinguishes correction from explicit forgetting and requests JSON format for maintenance calls. A correction does not purge pending messages. Profile proposals are still validated for completion, format, size and current revision.

Unit tests exercise both conflict directions, including stale NO_CHANGE, one bounded rebase for tool updates, unchanged-file handling, retained automatic interval, payload age markers, backup rotation, invalid responses and DEBUG source/outcome/duration without profile text. Full suite: 197 tests passed. No voice, search, or model configuration changed for this hybrid step; only memory-maintenance calls additionally request JSON format.

Privacy exception inherited from the earlier implementation: explicit forgetting and confirmed full clearing purge the old pending buffer/backups to prevent deleted information from returning. Normal save/update/correction operations do not change that buffer or its message count. Selective forgetting with a preserved analysis count would require a separately agreed buffer-redaction design.
