import math
import statistics

UNAVAILABLE = "unavailable"
NANOSECONDS_PER_SECOND = 1_000_000_000
RATE_UNIT = "tok/s"
DECIMALS = 1


def is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def is_amount(value) -> bool:
    return is_number(value) and value >= 0


def tokens_per_second(tokens, duration_ns):
    if not is_number(tokens) or not is_number(duration_ns) or tokens < 0 or duration_ns <= 0:
        return UNAVAILABLE
    return round(tokens / (duration_ns / NANOSECONDS_PER_SECOND), DECIMALS)


def median_rate(rates):
    known = [rate for rate in rates if is_number(rate)]
    return round(statistics.median(known), DECIMALS) if known else UNAVAILABLE


def unavailable_count(rates) -> int:
    return sum(1 for rate in rates if not is_number(rate))


def median_seconds(times):
    known = [seconds for seconds in times if is_amount(seconds)]
    return round(statistics.median(known), 3) if known else UNAVAILABLE


def token_total(replies, count_key):
    counts = [reply.get(count_key) for reply in replies]
    if not counts or not all(is_amount(count) for count in counts):
        return UNAVAILABLE
    return sum(counts)


def fewest_tokens(replies, count_key):
    counts = [reply.get(count_key) for reply in replies]
    return min(counts) if counts and all(map(is_amount, counts)) else UNAVAILABLE


def reply_totals(replies, count_key, duration_key):
    if not replies:
        return None, None
    counts = [reply.get(count_key) for reply in replies]
    durations = [reply.get(duration_key) for reply in replies]
    if not all(is_amount(value) for value in counts + durations):
        return None, None
    return sum(counts), sum(durations)


def reply_rate(replies, count_key, duration_key):
    return tokens_per_second(*reply_totals(replies, count_key, duration_key))


def generated_rate(replies):
    return reply_rate(replies, "eval_count", "eval_duration")


def prompt_rate(replies):
    return reply_rate(replies, "prompt_eval_count", "prompt_eval_duration")


def sample(reply, count_key, duration_key):
    count, duration = reply.get(count_key), reply.get(duration_key)
    seconds = round(duration / NANOSECONDS_PER_SECOND, 3) if is_number(duration) else UNAVAILABLE
    return {"tokens": count if is_number(count) else UNAVAILABLE, "seconds": seconds}


def shown(rate, replies, count_key, duration_key, show_inputs):
    if not show_inputs:
        return rate
    return {"value": rate, "unit": RATE_UNIT, "samples": [sample(reply, count_key, duration_key) for reply in replies]}
