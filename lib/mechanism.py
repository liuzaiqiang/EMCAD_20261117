"""RCPS · 困难点比例课程调度。两轮均从 0.75 减去参数值的困难点占比开始，前半程线性恢复到 0.75。总点数、选点评分和推理保持原样。"""
def hard_ratio(progress, strength):
    return 0.75 - strength * max(0.0, 1 - 2 * progress)
