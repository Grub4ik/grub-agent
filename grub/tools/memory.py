"""Hybrid profile updates; destructive actions still require user intent."""
import re

MEMORY_UPDATE_SCHEMA = {
    'type': 'object',
    'properties': {'instruction': {
        'type': 'string', 'minLength': 1, 'maxLength': 2000,
        'description': 'Propose saving or updating confirmed durable user facts, preferences, interests or projects. A question alone is not evidence of an interest. Never save credentials or guesses.',
    }},
    'required': ['instruction'], 'additionalProperties': False,
}


def update_memory(memory, llm, instruction):
    destructive = re.search(r'забуд|удал|очист|forget|remove|clear', instruction, re.I)
    user_intent = re.search(r'забуд|удал|очист|forget|remove|clear|поправк|продал|(?:обнов|измен|update|change).{0,40}(?:памят|профил|memory|profile)', memory.user_instruction, re.I)
    if destructive and not user_intent and not memory.clear_authorized:
        raise ValueError('Forgetting or clearing memory requires a user request')
    return memory.update(llm, instruction)
