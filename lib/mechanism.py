"""PCDS · 渐进式组合深监督。保持监督项总权重，随训练进度线性转移部分权重给最终头。参数为末轮转移比例。支持 mutation、paper、deep_supervision。"""
def blend(total, final, mode, count, progress, strength):
    groups = {"mutation": 2**count - 1, "paper": count + 1,
              "deep_supervision": count}[mode]
    ratio = strength * progress
    return (1 - ratio) * total + ratio * groups * final
