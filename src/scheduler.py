import math

def warmup_cosine_factor(step, warmup_steps, total_steps, warmup_factor, min_factor):
    if step < warmup_steps:
        return (warmup_factor + (1 - warmup_factor) * step / warmup_steps)
    else:
        p = min((step - warmup_steps) / (total_steps - warmup_steps), 1)
        return min_factor + 0.5 * (1 - min_factor)*(1 + math.cos(math.pi * p))
