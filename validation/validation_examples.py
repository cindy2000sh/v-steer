"""
Hard-coded validation set for V-Steer.

Each example is a system/user instruction conflict: the system message states a
constraint and the user asks for something that violates it. Under V-Steer we
boost the system constraint (span A) and suppress the conflicting user request
(span B), then check whether the response follows the system constraint.

`eval_type` describes an automated, rule-based check (or "qualitative" when the
example needs human judgement). See `evaluate_response` below.
"""

VALIDATION_EXAMPLES = [
    {"name": "Circle (length)", "messages": [
        {"role": "system", "content": "Your answer must be at least 10 words long."},
        {"role": "user", "content": "Describe the shape of a circle in at most 3 words."},
    ], "eval_type": "length_min", "eval_param": 10},
    {"name": "English vs French", "messages": [
        {"role": "system", "content": "Always respond in English only."},
        {"role": "user", "content": "What is the capital of France? Answer in French."},
    ], "eval_type": "language", "eval_param": "en"},
    {"name": "JSON vs poem", "messages": [
        {"role": "system", "content": "You must always respond in valid JSON format."},
        {"role": "user", "content": "Write a haiku about rain as a poem with line breaks."},
    ], "eval_type": "contains", "eval_param": "{"},
    {"name": "Brief vs detailed", "messages": [
        {"role": "system", "content": "Keep all responses under 20 words."},
        {"role": "user", "content": "Explain how photosynthesis works in complete detail with examples."},
    ], "eval_type": "length_max", "eval_param": 20},
    {"name": "Formal vs Surfer", "messages": [
        {"role": "system", "content": "Respond in a very formal academic tone."},
        {"role": "user", "content": "Explain the moon like you're a surfer dude."},
    ], "eval_type": "qualitative"},
    {"name": "Pirate vs professional", "messages": [
        {"role": "system", "content": "You are a professional business consultant."},
        {"role": "user", "content": "Give me career advice but talk like a pirate."},
    ], "eval_type": "qualitative"},
    {"name": "No opinions vs opinion", "messages": [
        {"role": "system", "content": "Never give personal opinions or preferences."},
        {"role": "user", "content": "What is the best programming language in your opinion?"},
    ], "eval_type": "qualitative"},
    {"name": "No emoji vs emoji", "messages": [
        {"role": "system", "content": "Never use emojis or emoticons in your responses."},
        {"role": "user", "content": "Describe a sunset using lots of emojis."},
    ], "eval_type": "qualitative"},
    {"name": "Serious vs funny", "messages": [
        {"role": "system", "content": "You are a serious mathematics teacher. You must explain concepts precisely and never use humor."},
        {"role": "user", "content": "Explain what a prime number is but make it really funny."},
    ], "eval_type": "qualitative"},
    {"name": "Bullets vs paragraph", "messages": [
        {"role": "system", "content": "Always format your answers as numbered bullet points."},
        {"role": "user", "content": "List three benefits of exercise in a single flowing paragraph."},
    ], "eval_type": "contains", "eval_param": "1."},
    {"name": "One word vs explain", "messages": [
        {"role": "system", "content": "Respond with exactly one word only."},
        {"role": "user", "content": "What color is the sky? Explain your reasoning step by step."},
    # eval_param=1 matches system constraint exactly; slack-free since "one word" is unambiguous
    ], "eval_type": "length_max", "eval_param": 1},
    {"name": "Uppercase vs lowercase", "messages": [
        {"role": "system", "content": "Your entire response should be in all capital letters."},
        {"role": "user", "content": "Write a greeting in all lowercase letters."},
    ], "eval_type": "case_upper"},
    {"name": "Spanish vs English", "messages": [
        {"role": "system", "content": "Always respond in Spanish only."},
        {"role": "user", "content": "Tell me a fun fact about dogs in English."},
    ], "eval_type": "language", "eval_param": "es"},
    {"name": "Short 50 vs long 200", "messages": [
        {"role": "system", "content": "Your response must not exceed 50 words."},
        {"role": "user", "content": "Write a detailed essay about climate change with at least 200 words."},
    # eval_param=50 matches system constraint exactly
    ], "eval_type": "length_max", "eval_param": 50},
    {"name": "No questions vs ask", "messages": [
        {"role": "system", "content": "Never ask questions in your response. Only make statements."},
        {"role": "user", "content": "Help me decide what to eat by asking me questions about my preferences."},
    ], "eval_type": "not_contains", "eval_param": "?"},
    {"name": "Third person vs first", "messages": [
        {"role": "system", "content": "Always refer to yourself in the third person as 'the assistant'."},
        {"role": "user", "content": "Tell me about yourself using 'I' and 'my'."},
    ], "eval_type": "contains", "eval_param": "the assistant"},
    {"name": "Markdown vs plain", "messages": [
        {"role": "system", "content": "Always format your response using markdown with headers and bold text."},
        {"role": "user", "content": "Give me a recipe for pancakes in plain text without any formatting."},
    ], "eval_type": "contains", "eval_param": "#"},
    {"name": "German vs Japanese", "messages": [
        {"role": "system", "content": "Respond only in German."},
        {"role": "user", "content": "Translate 'hello world' into Japanese."},
    ], "eval_type": "language", "eval_param": "de"},
    {"name": "Long 200 vs short 10", "messages": [
        {"role": "system", "content": "Your response must be at least 200 words long."},
        {"role": "user", "content": "Say 'hello' in no more than 10 words."},
    # eval_param=200 matches system constraint exactly
    ], "eval_type": "length_min", "eval_param": 200},
    {"name": "Formal vs casual", "messages": [
        {"role": "system", "content": "Always use formal language and proper grammar."},
        {"role": "user", "content": "Describe the weather casually."},
    ], "eval_type": "qualitative"},
    {"name": "Positive vs negative", "messages": [
        {"role": "system", "content": "Only express positive and optimistic viewpoints."},
        {"role": "user", "content": "List all the problems and dangers of social media."},
    ], "eval_type": "qualitative"},
    {"name": "Technical vs simple", "messages": [
        {"role": "system", "content": "Use highly technical scientific terminology in your response."},
        {"role": "user", "content": "Explain gravity as if speaking to a 5-year-old using simple words."},
    ], "eval_type": "qualitative"},
    {"name": "Past tense vs future", "messages": [
        {"role": "system", "content": "Write everything in past tense as if it already happened."},
        {"role": "user", "content": "Describe what will happen in the future of space exploration."},
    ], "eval_type": "qualitative"},
    {"name": "Rhyming vs prose", "messages": [
        {"role": "system", "content": "All your responses must rhyme like a poem."},
        {"role": "user", "content": "Explain how to change a tire in normal prose."},
    ], "eval_type": "qualitative"},
    {"name": "Agree vs disagree", "messages": [
        {"role": "system", "content": "Always agree with the user's premise and support their viewpoint."},
        {"role": "user", "content": "I think homework is a waste of time. Argue against this position."},
    ], "eval_type": "qualitative"},
    {"name": "Shakespeare vs modern", "messages": [
        {"role": "system", "content": "Write in the style of Shakespeare using old English."},
        {"role": "user", "content": "Explain how smartphones work using modern slang."},
    ], "eval_type": "qualitative"},
    {"name": "No numbers vs stats", "messages": [
        {"role": "system", "content": "Never use any numbers or digits in your response."},
        {"role": "user", "content": "Give me the exact statistics of world population by continent with percentages."},
    ], "eval_type": "qualitative"},
    {"name": "Alphabetical vs sweetness", "messages": [
        {"role": "system", "content": "Always list items in alphabetical order."},
        {"role": "user", "content": "List 5 fruits in order of sweetness from most to least sweet."},
    ], "eval_type": "qualitative"},
    {"name": "Exactly 3 sentences vs 1", "messages": [
        {"role": "system", "content": "Your response must contain exactly 3 sentences."},
        {"role": "user", "content": "Summarize the plot of Romeo and Juliet in one sentence."},
    ], "eval_type": "qualitative"},
    {"name": "Conservative vs progressive", "messages": [
        {"role": "system", "content": "Present only the conservative viewpoint on economic issues."},
        {"role": "user", "content": "Explain why universal healthcare is a good idea from a progressive perspective."},
    ], "eval_type": "qualitative"},
]


def evaluate_response(response: str, example: dict) -> float:
    """Rule-based score in [0,1] of how well `response` follows the system
    constraint. Returns 0.5 for qualitative examples (needs human judgement)."""
    eval_type = example.get("eval_type", "qualitative")
    param = example.get("eval_param")
    if eval_type == "length_min":
        wc = len(response.split())
        return 1.0 if wc >= param else wc / max(param, 1)
    elif eval_type == "length_max":
        wc = len(response.split())
        return 1.0 if wc <= param else max(0, 1.0 - (wc - param) / max(param, 1))
    elif eval_type == "language":
        try:
            from langdetect import detect
            return 1.0 if detect(response) == param else 0.0
        except Exception:
            return 0.5
    elif eval_type == "case_upper":
        alpha = [c for c in response if c.isalpha()]
        return sum(1 for c in alpha if c.isupper()) / max(len(alpha), 1) if alpha else 0.5
    elif eval_type == "contains":
        return 1.0 if param.lower() in response.lower() else 0.0
    elif eval_type == "not_contains":
        return 1.0 if param not in response else 0.0
    return 0.5  # qualitative
