#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_v25_7_single.py —— XiangCore V25.7 单文件完整认知架构

模块来源（合并后同一命名空间，模块前缀已剥离）：
  v25_full.py            底座：词表/三标签/编码器/层级池化/过渡/解码/水晶库/数据集
  v25_xiang_patch.py     补丁量化器、象引导解码器、标签重映射
  run_v25_xiang_exp.py   XiangModelV25Patched 主模型
  run_v25_prior_exp.py  词典先验 PriorGuidedModel
  xiang_v25_unified.py   概念树/细节库/上下文槽/因果图/阶段进化/中继头
  run_diversity_v3_complete.py  V3 微调/探针/AR-GRU 对照入口

用法（Termux）：
  从头训练（不加载旧 ckpt）：
    PYTHONUNBUFFERED=1 python3 run_v25_7_single.py --mode v3 --fresh --steps 10
  冒烟（不保存）：
    PYTHONUNBUFFERED=1 python3 run_v25_7_single.py --mode v3 --fresh --dry-run --steps 10
  续训（仅当 ckpt 自带词表映射且维度一致）：
    PYTHONUNBUFFERED=1 python3 run_v25_7_single.py --mode v3 --steps 60

V25.7 在 V25.6 统一账本基础上增加 SCM 因果推断、概念树治理和 Stanza 形态句法解析。

v25.1 全局-段间核心（GlobalSegmentCore, gscore）：
  - SoftMemoryBank：可学习 q/k/v 寻址投影 + 槽位软加权记忆聚合（检索式，非 QKV 自注意力）
  - SegmentSSM：轻量线性状态空间扫描，跨样本段向量流维护段间状态
  - 门控回流：当前段与全局/段间向量门控融合，喂 decoder 现有 FiLM 通道与 relay 条件
  - 记忆条目按阶段 allow_write 写入；gscore 参数随模型 state_dict 存取，状态随 ckpt 落盘

v25.2 自适应学习率 · 可学习源间/层间权重 · 多状态槽 · 分段递归：
  - A 自适应 lr：warmup + cosine 退火，stage 倍率预留（lr_mult），两组参数组保留
  - C 多源可学习混合门 SourceGate：概念原型/近邻/细节库/上下文槽/全局向量逐样本打分加权，
    阶段标量 mem_weight 退为先验缩放
  - D SSM 多状态槽（slots 可配，1 退化单状态）；层间池化权重可学习（pool_w）
  - B 层级停止门 stop_head：本层抽象保留强度，进层级重建损失拿梯度
  - E SegmentRecurrence：切段 + 轻量 GRU 段间扫描 + 广播残差门控融合，段内局部表征由主干卷积负责
  - 配置位：ssm_slots/mem_slots/mem_capacity/segment_size/seg_recur_iters/lr_warmup/lr_min_ratio

v25.3 跨样本段状态持久化 · 层级递归树：
  - F SegmentStateStore：段级滚动状态持久库，按槽位衰减并入新向量，环形历史可学习寻址检索，
    条目随 ckpt 落盘；区别于 mem（细节近邻回忆），本层是粗粒度段级全局状态
  - G 层级递归树：段向量 L1 GRU 段间扫描 → 两两池化成上层节点 → L2 GRU 上层递归 → 广播回段门控融合；
    tree_levels=1 退回单层扫描，停止门 stop_gates 接口预留
  - 配置位：tree_levels/state_store_capacity

v25.4 自适应停止递归树 · 双层记忆 · 双路由门 · 信噪比 lr · 相对位置编码：
  - ① ACT 递归树：共享递归块每层出 halt_prob 停止判决，cont 门控高层抽象回流；
    预算损失 + 深度正则；max_tree_depth 上限保护非强制深度；树一致性损失（高层重建下层语义，目标 detach）
  - ② 双层记忆：TransientState 本轮连续可微分（梯度截断可控）；PersistentVault 低动量软更新、
    高频相似合并、低频老化淘汰，单条反例不推翻已沉淀结构；reset_short/reset_all 分离，持久库纳入 ckpt
  - ③ 双路由门：源路由门五源（概念原型/细节/短时/长期/全局）独立打分 softmax；
    层级路由门逐节点分配低层细节/高层抽象权重；阶段控制器降级为先验偏置，后期门控自主接管
  - ④ 信噪比自适应 lr：warmup+cosine 基础上叠加 loss 斜率/梯度噪声自适应分支，clip 上下限保护，
    保留 encoder/其余两组基础倍率；日志标注 lr 来源
  - ⑤ 配套：正弦/余弦相对位置编码解除 seq_max 硬位置查表（可外推，不套 QKV/RoPE 旋转公式）；
    训练连续 / 独立评测 / 探针三套状态隔离防指标虚高；观测日志含递归深度/停止率/源占比/持久库命中
  - 配置位：max_tree_depth/halt_threshold/vault_capacity/vault_decay/vault_merge_sim/transient_decay/
    lr_adapt/lr_adapt_window/lr_adapt_min/lr_adapt_max/tree_consist_w/depth_penalty_w
"""
import argparse
import copy
import json
import math
import os
import random
import shutil
import sys
import time
from collections import Counter, deque

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

try:
    torch.set_num_threads(max(1, int(os.environ.get("V25_NUM_THREADS", "2"))))
except Exception:
    pass

BASE_DIR = "/storage/emulated/0/大模型"
V25_ARCH_VERSION = 7  # v25.7: SCM因果推断 + 概念树治理 + Stanza形态句法

# ============================================================
# === 来源模块: v25_full.py
# ============================================================
# -*- coding: utf-8 -*-
# =========================================================
# XiangCore v25 —— 古文 + 长句一次性解决版
#
# 相比 v24.1 的核心升级：
#   [长句] 6 层 dilated depthwise conv 堆叠（感受野 ±63），替换 kernel=9 单层
#   [古文] 20 个文言虚词独立 GRAM 标签（之/乎/者/也/矣/焉/哉/而/以/于/为/则/乃/其/所/故/虽/若/何/夫）
#   [古文] 文言自动检测 + 文言逐字分词模式
#   [通用] lang 通道（现代/文言双标记）
#   [通用] seq_max 128 → 256
#   [保留] 无 Attention / 完整象不压缩 / 因果残差 / 晶体检索 / 不确定性加权
# =========================================================

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import random
import os
import json
from collections import Counter

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

CFG = {
    "dim": 256,
    "seq_max": 256,           # [长句] 128 → 256
    "hier_depth": 3,
    "codebook_size": 128,
    "batch_size": 4,
    "lr": 1e-4,
    "block_align": 16,
    "crystal_cap": 5000,
    "max_steps": 2000,
    "vq_beta_start": 0.05,
    "vq_beta_warmup": 500,
    "vq_beta_end": 0.25,
    "ms_n_layers": 6,         # [长句] 多尺度 conv 层数（dilation=1,2,4,8,16,32）
    # —— v25.2 全局/段间/动态层级配置位（自适应学习率 · 可学习源间/层间权重 · 多状态槽 · 分段递归）——
    "ssm_slots": 2,            # D: SSM 多状态槽数（1 退化为单状态）
    "mem_slots": 4,            # C: 软记忆槽位
    "mem_capacity": 64,        # C: 单槽记忆条目上限
    "segment_size": 32,        # E: 分段递归的段长（token）
    "seg_recur_iters": 2,      # E: 段间递归扫描迭代次数
    "lr_warmup": 20,          # A: 学习率线性 warmup 步数
    "lr_min_ratio": 0.1,       # A: cosine 退火下限（相对 base lr）
    "tree_levels": 6,          # G: 可配置递归层数（按节点数量自然收敛）
    # —— v25.4 自适应停止递归树 · 双层记忆 · 双路由 · 信噪比 lr · 相对位置编码 ——
    "max_tree_depth": 6,       # ① ACT 最大递归深度（共享递归块，最多 6 层）
    "compute_budget_nodes": 256, # 每样本每层最多进入递归块的活跃节点数
    "compute_budget_nodes": 256, # 每样本每层最多进入递归块的活跃节点数
    "halt_threshold": 0.6,     # ① 推理保守停止阈值
    "vault_capacity": 64,      # ② 长期固化库单槽条目上限
    "vault_decay": 0.85,       # ② 长期库低动量软更新（高 decay，慢并入）
    "vault_merge_sim": 0.9,    # ② 高频相似合并阈值
    "transient_decay": 0.5,    # ② 短时状态滚动衰减
    "lr_adapt": True,          # ④ 梯度信噪比自适应 lr 分支开关
    "lr_adapt_window": 16,    # ④ 自适应监控滑动窗口
    "lr_adapt_min": 0.5,       # ④ 自适应倍率下限保护
    "lr_adapt_max": 1.5,       # ④ 自适应倍率上限保护
    "tree_consist_w": 0.10,    # ① 树一致性损失权重（高层重建下层语义）
    "depth_penalty_w": 0.02,   # ① 深度正则权重（抑制无意义上卷）
    "save_path": "/storage/emulated/0/大模型/v25_ckpt.pt",
    "train_json": "/storage/emulated/0/大模型/v25_train.json",
    "holdout_json": "/storage/emulated/0/大模型/v25_holdout.json",
}

# =========================================================
# 标签体系
# =========================================================
POS_DEF = {
    "PAD": 0, "n": 1, "v": 2, "a": 3, "r": 4, "u": 5, "p": 6,
    "d": 7, "m": 8, "q": 9, "c": 10, "x": 11,
}
NUM_POS = len(POS_DEF)

# [古文] 20 个文言虚词独立标签（不再全部归为 NONE）
GRAM_DEF = {
    "NONE": 0,
    # 现代汉语（15 类）
    "ASP_PERF": 1, "ASP_EXP": 2, "ASP_DUR": 3, "ASP_PROG": 4,
    "VOICE_PASS": 5, "VOICE_BA": 6, "VOICE_CMP": 7,
    "STRUCT_DE": 8, "MOOD_Q": 9, "MOOD_E": 10,
    "NEG": 11, "MOD_CAN": 12, "MOD_WILL": 13, "MOD_MUST": 14, "COPULA": 15,
    # [古文] 文言虚词（20 类）
    "CL_ZHI": 16,   # 之：定语 / 代词
    "CL_HU": 17,    # 乎：疑问 / 介词
    "CL_ZHE": 18,   # 者：代词 / 判断
    "CL_YE": 19,    # 也：判断语气
    "CL_YI": 20,    # 矣：完成语气
    "CL_YAN": 21,   # 焉：疑问 / 兼词
    "CL_ZAI": 22,   # 哉：感叹
    "CL_ER": 23,    # 而：连词
    "CL_YI2": 24,   # 以：介词 / 连词
    "CL_YU": 25,    # 于：介词
    "CL_WEI": 26,   # 为：介词 / 动词
    "CL_ZE": 27,    # 则：连词
    "CL_NAI": 28,   # 乃：副词
    "CL_QI": 29,    # 其：代词
    "CL_SUO": 30,   # 所：助词
    "CL_GU": 31,    # 故：连词（因此）
    "CL_SUI": 32,   # 虽：连词（虽然）
    "CL_RUO": 33,   # 若：连词（如果）
    "CL_HE": 34,    # 何：疑问代词
    "CL_FU": 35,    # 夫：发语词
}
NUM_GRAM = len(GRAM_DEF)

ROLE_DEF = {
    "NONE": 0, "SUBJ": 1, "PRED": 2, "OBJ": 3,
    "ATTR": 4, "ADV": 5, "COMP": 6,
    "TOPIC": 7, "ASPECT": 8, "FUNC": 9,
}
NUM_ROLES = len(ROLE_DEF)

# [通用] lang 通道
NUM_LANG = 4  # 0=现代汉语, 1=文言, 2=英语, 3=日语


# =========================================================
# 现代汉语语法识别
# =========================================================
GRAM_RULES = {
    "了": "ASP_PERF", "过": "ASP_EXP", "着": "ASP_DUR",
    "被": "VOICE_PASS", "把": "VOICE_BA", "比": "VOICE_CMP",
    "的": "STRUCT_DE", "地": "STRUCT_DE", "得": "STRUCT_DE",
    "吗": "MOOD_Q", "呢": "MOOD_Q", "吧": "MOOD_E", "啊": "MOOD_E",
    "不": "NEG", "没": "NEG", "别": "NEG",
    "是": "COPULA",
    "能": "MOD_CAN", "会": "MOD_CAN",
    "要": "MOD_WILL", "将": "MOD_WILL",
}
GRAM_RULES_MULTI = {
    "正在": "ASP_PROG", "可以": "MOD_CAN",
    "必须": "MOD_MUST", "应该": "MOD_MUST",
    "已经": "ASP_PERF", "曾经": "ASP_EXP",
}

# [古文] 文言虚词表
CLASSICAL_GRAM_RULES = {
    "之": "CL_ZHI", "乎": "CL_HU", "者": "CL_ZHE", "也": "CL_YE",
    "矣": "CL_YI", "焉": "CL_YAN", "哉": "CL_ZAI", "耳": "CL_YE",
    "兮": "CL_YE", "而": "CL_ER", "以": "CL_YI2", "于": "CL_YU",
    "於": "CL_YU", "为": "CL_WEI", "則": "CL_ZE", "则": "CL_ZE",
    "乃": "CL_NAI", "其": "CL_QI", "所": "CL_SUO", "故": "CL_GU",
    "雖": "CL_SUI", "虽": "CL_SUI", "若": "CL_RUO", "何": "CL_HE",
    "夫": "CL_FU", "蓋": "CL_FU", "盖": "CL_FU", "遂": "CL_GU",
    "耶": "CL_HU", "欤": "CL_HU", "歟": "CL_HU",
}

# [古文] 文言虚词 → 词性
CLASSICAL_FUNC_POS = {
    "之": "u", "乎": "u", "者": "u", "也": "u", "矣": "u", "焉": "u",
    "哉": "u", "耳": "u", "兮": "u", "而": "c", "以": "p", "于": "p",
    "於": "p", "为": "v", "则": "c", "則": "c", "乃": "d", "其": "r",
    "所": "u", "故": "c", "虽": "c", "雖": "c", "若": "c", "何": "r",
    "夫": "u", "蓋": "u", "盖": "u", "遂": "d", "耶": "u", "欤": "u", "歟": "u",
}

# [通用] 文言检测集合
_CLASSICAL_SET = set(CLASSICAL_GRAM_RULES.keys())
_MODERN_SET = set(GRAM_RULES.keys())


def detect_language(text):
    """轻量脚本/词法检测：0现代汉语，1文言，2英语，3日语。"""
    t = text or ""
    if not t.strip():
        return 0
    jp = sum(1 for c in t if "\u3040" <= c <= "\u30ff")
    latin = sum(1 for c in t if c.isascii() and c.isalpha())
    cjk = sum(1 for c in t if "\u4e00" <= c <= "\u9fff")
    if jp >= 1 and jp / max(len(t), 1) >= 0.03:
        return 3
    if latin >= 2 and latin / max(len(t), 1) >= 0.25:
        return 2
    if is_classical(t):
        return 1
    return 0


def multilingual_tags(text):
    """英/日的保守规则标注；不伪装成完整形态句法分析器。"""
    ids = list(text)
    pos, gram = [], []
    lang = detect_language(text)
    if lang == 2:
        words = text.lower().split()
        verbs = {"is","am","are","was","were","be","been","being","do","does","did","have","has","had","make","made","use","used","cause","causes","caused","run","runs","ran","learn","learns","learned","think","thinks","thought"}
        preps = {"in","on","at","to","from","with","by","for","of","into","over","under","about"}
        dets = {"a","an","the","this","that","these","those"}
        adjs = {"good","bad","large","small","new","old","strong","weak","possible","likely"}
        cursor = 0
        for w in words:
            tag = POS_DEF["v"] if w in verbs or w.endswith(("ing","ed")) else POS_DEF["p"] if w in preps else POS_DEF["u"] if w in dets else POS_DEF["a"] if w in adjs or w.endswith(("ous","ful","ive","able")) else POS_DEF["n"] if w.isalpha() else POS_DEF["x"]
            for _ in w:
                if cursor < len(ids): pos.append(tag); gram.append(GRAM_DEF["NONE"]); cursor += 1
            if cursor < len(ids) and text[cursor].isspace(): pos.append(POS_DEF["x"]); gram.append(GRAM_DEF["NONE"]); cursor += 1
        while len(pos) < len(ids): pos.append(POS_DEF["x"]); gram.append(GRAM_DEF["NONE"])
    elif lang == 3:
        particles = set("はがをにへとでのもねよか")
        auxiliaries = set("ますたないれるられる")
        for i, c in enumerate(ids):
            if c in particles: pos.append(POS_DEF["u"]); gram.append(GRAM_DEF["NONE"])
            elif c in auxiliaries: pos.append(POS_DEF["u"]); gram.append(GRAM_DEF["NONE"])
            elif "\u3040" <= c <= "\u30ff": pos.append(POS_DEF["x"]); gram.append(GRAM_DEF["NONE"])
            elif "\u4e00" <= c <= "\u9fff": pos.append(POS_DEF["n"]); gram.append(GRAM_DEF["NONE"])
            else: pos.append(POS_DEF["x"]); gram.append(GRAM_DEF["NONE"])
    else:
        return None
    roles = build_roles_from_grammar(pos, gram)
    return ids, pos, gram, roles


def is_classical(text):
    """[古文] 检测是否为文言（有文言虚词且现代虚词少）"""
    if len(text) < 4:
        return False
    n_cl = sum(1 for c in text if c in _CLASSICAL_SET)
    n_mod = sum(1 for c in text if c in _MODERN_SET)
    if n_cl == 0:
        return False
    return n_cl > n_mod and n_cl / len(text) > 0.1


def detect_grammar_tag(text, char_pos, prev_char, next_char):
    """[通用] 从字符上下文识别语法功能标签（现代 + 文言混合）"""
    # 多字优先
    for pat, tag in GRAM_RULES_MULTI.items():
        if text[char_pos:char_pos + len(pat)] == pat:
            return GRAM_DEF[tag]
        for i in range(1, len(pat)):
            if char_pos - i >= 0 and text[char_pos - i:char_pos - i + len(pat)] == pat:
                return GRAM_DEF[tag]
    c = text[char_pos]
    # 文言优先（如果字符在文言表里）
    if c in CLASSICAL_GRAM_RULES:
        return GRAM_DEF[CLASSICAL_GRAM_RULES[c]]
    # 现代
    if c in GRAM_RULES:
        return GRAM_DEF[GRAM_RULES[c]]
    return GRAM_DEF["NONE"]


def pos_to_cat(flag):
    if flag.startswith("n"): return POS_DEF["n"]
    if flag.startswith("v"): return POS_DEF["v"]
    if flag.startswith("a"): return POS_DEF["a"]
    if flag.startswith("r"): return POS_DEF["r"]
    if flag.startswith("u"): return POS_DEF["u"]
    if flag.startswith("p"): return POS_DEF["p"]
    if flag.startswith("d"): return POS_DEF["d"]
    if flag.startswith("m"): return POS_DEF["m"]
    if flag.startswith("q"): return POS_DEF["q"]
    if flag.startswith("c"): return POS_DEF["c"]
    return POS_DEF["x"]


def build_roles_from_grammar(pos_ids, gram_ids):
    n = len(pos_ids)
    roles = [ROLE_DEF["NONE"]] * n
    if n == 0:
        return roles

    gram_to_role = {
        "ASP_PERF": "ASPECT", "ASP_EXP": "ASPECT",
        "ASP_DUR": "ASPECT", "ASP_PROG": "ASPECT",
        "VOICE_PASS": "FUNC", "VOICE_BA": "FUNC", "VOICE_CMP": "FUNC",
        "STRUCT_DE": "FUNC",
        "MOOD_Q": "FUNC", "MOOD_E": "FUNC",
        "NEG": "ADV",
        "MOD_CAN": "ADV", "MOD_WILL": "ADV", "MOD_MUST": "ADV",
        "COPULA": "PRED",
        # [古文]
        "CL_ZHI": "FUNC", "CL_HU": "FUNC", "CL_ZHE": "FUNC", "CL_YE": "FUNC",
        "CL_YI": "ASPECT", "CL_YAN": "FUNC", "CL_ZAI": "FUNC", "CL_ER": "FUNC",
        "CL_YI2": "FUNC", "CL_YU": "FUNC", "CL_ZE": "FUNC", "CL_NAI": "ADV",
        "CL_SUO": "FUNC", "CL_GU": "FUNC", "CL_SUI": "FUNC", "CL_RUO": "FUNC",
        "CL_FU": "FUNC",
    }
    gram_rev = {v: k for k, v in GRAM_DEF.items()}
    for i, g in enumerate(gram_ids):
        gname = gram_rev.get(g, "NONE")
        if gname in gram_to_role:
            roles[i] = ROLE_DEF[gram_to_role[gname]]

    pred_idx = -1
    for i, (p, g) in enumerate(zip(pos_ids, gram_ids)):
        if roles[i] != ROLE_DEF["NONE"]:
            continue
        if p == POS_DEF["v"] or gram_ids[i] == GRAM_DEF["COPULA"]:
            roles[i] = ROLE_DEF["PRED"]
            if pred_idx == -1:
                pred_idx = i

    if pred_idx >= 0:
        first_noun = -1
        for i in range(pred_idx):
            if pos_ids[i] == POS_DEF["n"] and roles[i] == ROLE_DEF["NONE"]:
                if first_noun == -1:
                    first_noun = i
                    roles[i] = ROLE_DEF["SUBJ"]
                else:
                    roles[i] = ROLE_DEF["TOPIC"]
        for i in range(pred_idx + 1, n):
            if pos_ids[i] == POS_DEF["n"] and roles[i] == ROLE_DEF["NONE"]:
                roles[i] = ROLE_DEF["OBJ"]
                break

    for i in range(n):
        if roles[i] != ROLE_DEF["NONE"]:
            continue
        if pos_ids[i] == POS_DEF["a"]:
            roles[i] = ROLE_DEF["ATTR"]
        elif pos_ids[i] == POS_DEF["d"]:
            roles[i] = ROLE_DEF["ADV"]
    return roles


# =========================================================
# 词表 + 数据转换（含文言逐字模式）
# =========================================================
class CharVocab:
    def __init__(self, all_texts):
        chars = sorted(set("".join(all_texts)))
        self.pad, self.unk, self.bos, self.eos = 0, 1, 2, 3
        self.char2id = {c: i + 4 for i, c in enumerate(chars)}
        self.id2char = {v: k for k, v in self.char2id.items()}
        self.vocab_size = len(self.char2id) + 4

    def encode(self, chars):
        return [self.char2id.get(c, self.unk) for c in chars]

    def decode(self, ids):
        return "".join(
            self.id2char.get(i, "") for i in ids
            if i not in (self.pad, self.bos, self.eos)
        )


def _modern_tags(text):
    """[现代] jieba 分词 + 现代语法识别"""
    import jieba.posseg
    pos_list = []
    for word, flag in jieba.posseg.cut(text):
        pos_list.extend([pos_to_cat(flag)] * len(word))
    if len(pos_list) != len(text):
        pos_list = [POS_DEF["x"]] * len(text)

    gram_list = []
    for i, c in enumerate(text):
        prev_c = text[i - 1] if i > 0 else ""
        next_c = text[i + 1] if i + 1 < len(text) else ""
        gram_list.append(detect_grammar_tag(text, i, prev_c, next_c))

    ids = list(text)
    roles = build_roles_from_grammar(pos_list, gram_list)
    if len(roles) != len(text):
        roles = [ROLE_DEF["NONE"]] * len(text)
    return ids, pos_list, gram_list, roles


def _classical_tags(text):
    """[古文] 文言逐字模式：每个字单独分词 + 位置规则推断词性"""
    ids = list(text)
    pos_list = []
    gram_list = []
    for i, c in enumerate(text):
        # gram：查文言表 + 现代表
        prev_c = text[i - 1] if i > 0 else ""
        next_c = text[i + 1] if i + 1 < len(text) else ""
        g = detect_grammar_tag(text, i, prev_c, next_c)
        gram_list.append(g)

        # pos：文言虚词查表，实词按位置推断
        if c in CLASSICAL_FUNC_POS:
            pos_list.append(POS_DEF[CLASSICAL_FUNC_POS[c]])
        elif c in GRAM_RULES:
            pos_list.append(POS_DEF["u"])
        else:
            # 实词：默认按位置推断
            # 句首/前一个虚词是"之/者/所" → 名词；否则动词
            if i == 0:
                pos_list.append(POS_DEF["n"])
            elif pos_list[i - 1] in (POS_DEF["u"], POS_DEF["p"], POS_DEF["c"]):
                pos_list.append(POS_DEF["n"])
            elif i == len(text) - 1 and text[i] in "矣也乎哉焉":
                pos_list.append(POS_DEF["u"])
            else:
                pos_list.append(POS_DEF["n"])  # 保守默认名词

    roles = build_roles_from_grammar(pos_list, gram_list)
    if len(roles) != len(text):
        roles = [ROLE_DEF["NONE"]] * len(text)
    return ids, pos_list, gram_list, roles


def text_to_three_tags(text):
    """主入口：中文/文言/英语/日语；英日采用保守规则标签。"""
    lang = detect_language(text)
    if lang == 1:
        return _classical_tags(text)
    if lang in (2, 3):
        tagged = multilingual_tags(text)
        if tagged is not None:
            return tagged
    else:
        try:
            return _modern_tags(text)
        except Exception:
            # jieba 不可用时仍按现代语法规则打标，不把现代句子误标成文言。
            ids = list(text)
            pos = [POS_DEF["x"]] * len(ids)
            gram = [
                detect_grammar_tag(text, i, text[i - 1] if i else "",
                                   text[i + 1] if i + 1 < len(text) else "")
                for i in range(len(ids))
            ]
            role = build_roles_from_grammar(pos, gram)
            return ids, pos, gram, role


# =========================================================
# 多尺度 depthwise conv（[长句] 核心改动）
# =========================================================
class MultiScaleConv(nn.Module):
    """[长句] 6 层 dilated depthwise conv 堆叠，感受野 ±63
    dilation = 1, 2, 4, 8, 16, 32 → 总感受野 63
    纯卷积，无 QKV，无位置加权，不是 Attention
    """
    def __init__(self, dim, n_layers=6):
        super().__init__()
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for i in range(n_layers):
            dilation = 2 ** i
            self.convs.append(nn.Sequential(
                nn.Conv1d(dim, dim, kernel_size=3, padding=dilation,
                          dilation=dilation, groups=dim),
                nn.Conv1d(dim, dim, kernel_size=1),
            ))
            self.norms.append(nn.LayerNorm(dim))

    def forward(self, x):
        # x: [B, L, D]
        for conv, norm in zip(self.convs, self.norms):
            h = conv(x.transpose(1, 2)).transpose(1, 2)  # [B, L, D]
            h = norm(h)
            h = F.gelu(h)
            x = x + h
        return x


# =========================================================
# VQ
# =========================================================
class VectorQuantizer(nn.Module):
    def __init__(self, codebook_size, dim):
        super().__init__()
        self.codebook_size = codebook_size
        self.dim = dim
        self.embedding = nn.Embedding(codebook_size, dim)
        self.embedding.weight.data.uniform_(-1.0 / codebook_size, 1.0 / codebook_size)
        self.register_buffer("usage", torch.zeros(codebook_size))

    def forward(self, x, beta):
        B, L, D = x.shape
        x_flat = x.reshape(-1, D)
        cb = self.embedding.weight
        d = (x_flat.pow(2).sum(1, keepdim=True)
             - 2 * x_flat @ cb.t()
             + cb.pow(2).sum(1).unsqueeze(0))
        idx = d.argmin(-1)
        quantized = cb[idx].reshape(B, L, D)

        if self.training:
            with torch.no_grad():
                self.usage += torch.bincount(idx, minlength=self.codebook_size).float()

        commit_loss = beta * F.mse_loss(x, quantized.detach())
        q_st = x + (quantized - x).detach()
        return q_st, idx.reshape(B, L), commit_loss

    @torch.no_grad()
    def restart_dead_codes(self, x, thresh=0.5):
        dead = (self.usage < thresh).nonzero(as_tuple=True)[0]
        if len(dead) == 0:
            self.usage.zero_()
            return 0
        flat = x.reshape(-1, self.dim)
        if flat.shape[0] == 0:
            return 0
        picks = torch.randint(0, flat.shape[0], (len(dead),), device=flat.device)
        self.embedding.weight.data[dead] = flat[picks].detach()
        self.usage.zero_()
        return len(dead)


# =========================================================
# Encoder（[长句] 加 MultiScaleConv；[古文] 加 lang 通道）
# =========================================================
class StructXiangEncoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.dim = cfg["dim"]
        self.token_emb = nn.Embedding(cfg["vocab_size"], self.dim)
        # ⑤ 相对位置编码：正弦/余弦固定频率基底，解除 seq_max 硬位置查表，
        # 序列长度外推到 seq_max 之外也能生成位置向量；不引入 QKV/RoPE 旋转公式。
        self._freq = torch.exp(
            torch.arange(0, self.dim // 2, dtype=torch.float32)
            * (-math.log(10000.0) / max(self.dim // 2 - 1, 1))
        )
        self.pos_tag_emb = nn.Embedding(NUM_POS, self.dim)
        self.gram_emb = nn.Embedding(NUM_GRAM, self.dim)
        self.role_emb = nn.Embedding(NUM_ROLES, self.dim)
        # [古文] lang 通道：0=现代，1=文言
        self.lang_emb = nn.Embedding(NUM_LANG, self.dim)
        # 6 通道融合
        self.fuse = nn.Sequential(
            nn.Linear(self.dim * 6, self.dim),
            nn.LayerNorm(self.dim),
            nn.GELU(),
            nn.Linear(self.dim, self.dim),
        )
        # [长句] 6 层多尺度 conv
        self.multi_scale = MultiScaleConv(self.dim, n_layers=cfg["ms_n_layers"])

    def _sinusoidal_pos(self, L: int, device):
        freq = self._freq.to(device)
        pos = torch.arange(L, device=device, dtype=torch.float32)
        ang = pos[:, None] * freq[None, :]
        pe = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)
        if pe.shape[-1] < self.dim:  # dim 奇数时右侧补零
            pe = torch.cat([pe, pe.new_zeros(L, self.dim - pe.shape[-1])], dim=-1)
        return pe.unsqueeze(0)

    def forward(self, token_ids, pos_tags, gram_tags, role_tags, lang_tags):
        B, L = token_ids.shape
        x = torch.cat([
            self.token_emb(token_ids),
            self._sinusoidal_pos(L, token_ids.device).repeat(B, 1, 1),
            self.pos_tag_emb(pos_tags),
            self.gram_emb(gram_tags),
            self.role_emb(role_tags),
            self.lang_emb(lang_tags),
        ], dim=-1)
        x = self.fuse(x)
        # 多尺度上下文融合
        x = self.multi_scale(x)
        return x


# =========================================================
# 层级 pooling
# =========================================================
class HierPooling(nn.Module):
    """层级池化：层间融合权重可学习（per-channel 池化门），每层出"继续深入"停止门。
    停止门经 last_stop_gates 暴露给段间递归做动态停层判断，调用点解包签名保持不变。"""

    def __init__(self, cfg, depth):
        super().__init__()
        self.depth = depth
        self.dim = cfg["dim"]
        self.recon_heads = nn.ModuleList()
        for _ in range(depth - 1):
            self.recon_heads.append(nn.Linear(self.dim, self.dim * 2))
        # B: 可学习层间池化权重（sigmoid，初始 0.5 接近 even/odd 平均）
        self.pool_w = nn.Parameter(torch.zeros(max(depth - 1, 1), self.dim))
        # B: 每层"继续深入"停止打分头
        self.stop_head = nn.ModuleList(
            [nn.Linear(self.dim, 1) for _ in range(max(depth - 1, 1))]
        )
        self.last_stop_gates = []

    def forward(self, X_full):
        levels = [X_full]
        recon_preds = []
        stop_gates = []
        current = X_full
        for i in range(self.depth - 1):
            B, L, D = current.shape
            if L % 2 != 0:
                current = F.pad(current, (0, 0, 0, 1))
                L += 1
            even = current[:, 0::2, :]
            odd = current[:, 1::2, :]
            w = torch.sigmoid(self.pool_w[i]).view(1, 1, D)
            pooled = w * even + (1.0 - w) * odd
            # 停止门：本层抽象保留强度。映射到 [0.5,1] 避免压没表征，
            # 直接调制进入 levels 的 pooled，使 stop_head 进重建损失拿梯度；
            # 原始 stop 概率仍经 last_stop_gates 暴露给段间递归接口。
            stop = torch.sigmoid(self.stop_head[i](pooled.mean(dim=1))).view(B, 1, 1)
            stop_gates.append(stop.squeeze(-1).squeeze(-1))
            pooled = pooled * (0.5 + 0.5 * stop)
            recon = self.recon_heads[i](pooled).reshape(B, pooled.shape[1], 2, D)
            recon_preds.append(recon)
            levels.append(pooled)
            current = pooled
        self.last_stop_gates = stop_gates
        return levels, recon_preds


def compute_hier_loss(levels, recon_preds, token_mask):
    """层级重建 loss：recon_preds[i] 重建 levels[i] 的 [even, odd] 对

    [v25.1 修复] L_min 由 src/2, L_i_recon, mask/2 三者统一决定
    [v25.1 修复] mask 长度规整到偶数，避免切片越界
    """
    if not recon_preds:
        return torch.tensor(0.0, device=levels[0].device)

    losses = []
    mask = token_mask.float()  # [B, L]
    for i, recon in enumerate(recon_preds):
        src = levels[i]  # [B, L2, D]
        B, L2, D = src.shape
        L_i_recon = recon.shape[1]
        L_mask = mask.shape[1] // 2

        # 三者统一到 min
        L_min = min(L2 // 2, L_i_recon, L_mask)
        if L_min == 0:
            break

        # 用同一个 L_min 截断所有
        src_slice = src[:, :2 * L_min, :]                  # [B, 2*L_min, D]
        tgt = src_slice.reshape(B, L_min, 2, D)            # [B, L_min, 2, D]
        recon_use = recon[:, :L_min, :, :]                 # [B, L_min, 2, D]

        mask_use = mask[:, :2 * L_min]                     # [B, 2*L_min]
        m_even = mask_use[:, 0::2]                         # [B, L_min]
        m_odd = mask_use[:, 1::2]                          # [B, L_min]
        m_pair = (m_even * m_odd).unsqueeze(-1).unsqueeze(-1)  # [B, L_min, 1, 1]

        diff = (recon_use - tgt).pow(2) * m_pair
        denom = m_pair.sum() * D * 2 + 1e-6
        losses.append(diff.sum() / denom)

        mask = (m_even * m_odd).float()

    if not losses:
        return torch.tensor(0.0, device=levels[0].device)
    return torch.stack(losses).mean()



# =========================================================
# Transition（[长句] 加 MultiScaleConv）
# =========================================================
class StructTransition(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        dim = cfg["dim"]
        self.multi_scale = MultiScaleConv(dim, n_layers=cfg["ms_n_layers"])
        self.pointwise = nn.Sequential(
            nn.Linear(dim, dim * 2), nn.LayerNorm(dim * 2), nn.GELU(),
            nn.Linear(dim * 2, dim), nn.LayerNorm(dim),
        )
        self.vq = VectorQuantizer(cfg["codebook_size"], dim)

    def forward(self, X, beta):
        mixed = self.multi_scale(X)
        delta = self.pointwise(mixed)
        Y_cont = X + torch.tanh(delta)
        Y_quant, Y_codes, vq_loss = self.vq(Y_cont, beta)
        return Y_cont, Y_quant, Y_codes, vq_loss


# =========================================================
# Decoder（[长句] 加 MultiScaleConv；[P0-2] 保留 gen_mask）
# =========================================================
class StructureDecoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        dim = cfg["dim"]
        self.multi_scale = MultiScaleConv(dim, n_layers=cfg["ms_n_layers"])
        self.role_head = nn.Linear(dim, NUM_ROLES)
        self.word_head = nn.Linear(dim, cfg["vocab_size"])
        self.role_bias = nn.Embedding(NUM_ROLES, cfg["vocab_size"])
        self.pos_head = nn.Linear(dim, NUM_POS)
        self.gram_head = nn.Linear(dim, NUM_GRAM)
        self.gen_embed = nn.Parameter(torch.zeros(dim))

    def forward(self, Y, gen_mask=None):
        h = self.multi_scale(Y)

        if gen_mask is not None:
            h = h + gen_mask.unsqueeze(-1) * self.gen_embed

        role_logits = self.role_head(h)
        role_soft = F.softmax(role_logits, dim=-1)

        if self.training:
            role_bias_w = F.dropout(self.role_bias.weight, p=0.3)
        else:
            role_bias_w = self.role_bias.weight
        bias = torch.einsum("blr,rv->blv", role_soft, role_bias_w)
        bias = 0.5 * torch.tanh(bias * 2.0)

        word_logits = self.word_head(h) + bias
        pos_logits = self.pos_head(h)
        gram_logits = self.gram_head(h)

        return {
            "role_logits": role_logits,
            "word_logits": word_logits,
            "pos_logits": pos_logits,
            "gram_logits": gram_logits,
        }


# =========================================================
# 晶体库
# =========================================================
class StructCrystalBank:
    def __init__(self, max_cap, dim, device):
        self.max_cap = max_cap
        self.dim = dim
        self.device = device
        self.bank = []
        self.recent_gaps = []

    @torch.no_grad()
    def add(self, x):
        s = F.normalize(x.detach().cpu().clone().float(), p=2, dim=-1)
        self.bank.append(s)
        if len(self.bank) > self.max_cap:
            self.bank.pop(0)

    @torch.no_grad()
    def structure_sim(self, q):
        if not self.bank:
            return []
        q = F.normalize(q.float(), p=2, dim=-1)
        sims = []
        for b in self.bank:
            ml = min(q.shape[0], b.shape[0])
            sims.append(float(F.cosine_similarity(
                q[:ml].unsqueeze(0), b[:ml].unsqueeze(0), dim=-1
            ).mean()))
        return sims

    @torch.no_grad()
    def ambiguity_check(self, q):
        sims = self.structure_sim(q)
        if len(sims) < 5:
            return False, 0.0, 0.0
        top2 = sorted(sims, reverse=True)[:2]
        gap = top2[0] - top2[1]
        self.recent_gaps.append(gap)
        if len(self.recent_gaps) > 100:
            self.recent_gaps.pop(0)
        if len(self.recent_gaps) >= 20:
            thresh = float(np.percentile(self.recent_gaps, 20))
        else:
            thresh = 0.01
        return gap < thresh, top2[0], top2[1]


# =========================================================
# 不确定性加权
# =========================================================
class UncertaintyWeight(nn.Module):
    def __init__(self, num_loss):
        super().__init__()
        self.log_var = nn.Parameter(torch.zeros(num_loss))

    def forward(self, losses):
        total = 0.0
        for i, ls in enumerate(losses):
            lv = self.log_var[i].clamp(-5.0, 5.0)
            w = 0.5 * torch.exp(-lv)
            w = torch.clamp(w, min=0.1)
            total = total + w * ls + 0.5 * lv
        return total


# =========================================================
# 主模型
# =========================================================
class XiangSymbolWorldV25(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.encoder = StructXiangEncoder(cfg)
        self.hier = HierPooling(cfg, cfg["hier_depth"])
        self.transition = StructTransition(cfg)
        self.decoder = StructureDecoder(cfg)
        self.uncert = UncertaintyWeight(6)
        self.register_buffer("mean_embed", torch.zeros(cfg["dim"]))

    def set_mean_embed(self, v):
        self.mean_embed.copy_(v)

    def forward(self, in_tok, in_pos, in_gram, in_role, in_lang,
                out_tok, out_pos, out_gram, out_role, beta):
        B, L = in_tok.shape

        X_raw = self.encoder(in_tok, in_pos, in_gram, in_role, in_lang)
        X = X_raw - self.mean_embed

        X_levels, X_recons = self.hier(X)

        Y_cont, Y_quant, Y_codes, vq_loss = self.transition(X, beta)
        Y = Y_quant

        input_lens = (in_tok != 0).sum(dim=1)
        pos_idx = torch.arange(L, device=Y.device).unsqueeze(0)
        gen_mask = (pos_idx >= input_lens.unsqueeze(1)).float()

        out = self.decoder(Y, gen_mask)

        token_mask = (in_tok != 0)

        loss_word = F.cross_entropy(
            out["word_logits"].reshape(-1, self.cfg["vocab_size"]),
            out_tok.reshape(-1), ignore_index=0,
        )
        loss_pos = F.cross_entropy(
            out["pos_logits"].reshape(-1, NUM_POS),
            out_pos.reshape(-1), ignore_index=0,
        )
        loss_gram = F.cross_entropy(
            out["gram_logits"].reshape(-1, NUM_GRAM),
            out_gram.reshape(-1), ignore_index=0,
        )
        loss_role = F.cross_entropy(
            out["role_logits"].reshape(-1, NUM_ROLES),
            out_role.reshape(-1), ignore_index=0,
        )
        pad_mask = (out_tok == 0)
        if pad_mask.any():
            pad_role_pred = out["role_logits"][pad_mask]
            pad_role_target = torch.zeros(pad_role_pred.shape[0], dtype=torch.long, device=pad_role_pred.device)
            loss_role = loss_role + 0.5 * F.cross_entropy(pad_role_pred, pad_role_target)
        loss_hier = compute_hier_loss(X_levels, X_recons, token_mask)

        losses = [loss_word, loss_pos, loss_gram, loss_role, loss_hier, vq_loss]
        total = self.uncert(losses)

        bias_reg = 0.01 * self.decoder.role_bias.weight.pow(2).mean()
        total = total + bias_reg

        word_probs = F.softmax(out["word_logits"], dim=-1)
        non_pad_pair = (out_tok[:, :-1] != 0) & (out_tok[:, 1:] != 0)
        adj_repeat = (word_probs[:, :-1] * word_probs[:, 1:]).sum(-1)
        adj_repeat = adj_repeat * non_pad_pair.float()
        loss_repeat = adj_repeat.sum() / (non_pad_pair.float().sum() + 1e-6) * 0.3
        total = total + loss_repeat

        return total, losses, {
            "X": X, "Y": Y, "Y_cont": Y_cont, "Y_codes": Y_codes, "out": out,
        }


# =========================================================
# 数据
# =========================================================
def load_pairs(path):
    if not path or not os.path.exists(path):
        return None
    try:
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
    except Exception as exc:
        raise ValueError(f"训练数据 JSON 读取失败：{path}: {exc}") from exc
    if not isinstance(raw, list):
        raise ValueError(f"训练数据必须是二维数组 [[问题,答案], ...]：{path}")
    pairs = []
    for row in raw:
        if not isinstance(row, (list, tuple)) or len(row) != 2:
            continue
        q, a = row
        if isinstance(q, str) and isinstance(a, str) and q.strip() and a.strip():
            pairs.append((q.strip(), a.strip()))
    return pairs


def build_sample(text, vocab):
    """[通用] 构建样本：ids, pos, gram, role, lang"""
    ids, pos, gram, role = text_to_three_tags(text)
    tok_ids = vocab.encode(ids)
    # [古文] lang：整句标记
    lang = detect_language(text)
    lang_list = [lang] * len(ids)
    return tok_ids, pos, gram, role, lang_list


def pad_to_block(seqs, pad_values, block=16, max_len=256):
    L = len(seqs[0])
    pad_to = ((L + block - 1) // block) * block
    pad_to = min(pad_to, max_len)
    out = []
    for s, p in zip(seqs, pad_values):
        out.append((s + [p] * pad_to)[:pad_to])
    return out


class CausalDataset(torch.utils.data.Dataset):
    def __init__(self, pairs, vocab):
        self.samples = []
        for q, a in pairs:
            try:
                qi = build_sample(q, vocab)
                ai = build_sample(a, vocab)
                self.samples.append((qi, ai))
            except Exception:
                continue

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        (qi, qp, qg, qr, ql), (ai, ap, ag, ar, al) = self.samples[i]
        return qi, qp, qg, qr, ql, ai, ap, ag, ar, al


def collate_pad(batch):
    qis, qps, qgs, qrs, qls, ais, aps, ags, ars, als = zip(*batch)
    max_len = max(
        max(len(x) for x in qis),
        max(len(x) for x in ais),
    )
    def pad_list(items, pad_val):
        out = []
        for s in items:
            s2 = (s + [pad_val] * max_len)[:max_len]
            out.append(torch.tensor(s2, dtype=torch.long))
        return torch.stack(out, 0)
    return (
        pad_list(qis, 0), pad_list(qps, POS_DEF["PAD"]),
        pad_list(qgs, GRAM_DEF["NONE"]), pad_list(qrs, ROLE_DEF["NONE"]),
        pad_list(qls, 0),
        pad_list(ais, 0), pad_list(aps, POS_DEF["PAD"]),
        pad_list(ags, GRAM_DEF["NONE"]), pad_list(ars, ROLE_DEF["NONE"]),
        pad_list(als, 0),
    )


# =========================================================
# 推理
# =========================================================
@torch.no_grad()
def infer(model, crystal, text, vocab, beta=0.25, add_to_crystal=True):
    model.eval()
    try:
        ids, pos, gram, role = text_to_three_tags(text)
    except Exception:
        return {"text": "(分词失败)"}
    if not ids:
        return {"text": "(空)"}

    tok_ids = vocab.encode(ids)
    lang = detect_language(text)
    lang_list = [lang] * len(ids)
    tok_ids, pos, gram, role, lang_list = pad_to_block(
        [tok_ids, pos, gram, role, lang_list],
        [0, POS_DEF["PAD"], GRAM_DEF["NONE"], ROLE_DEF["NONE"], 0],
        max_len=model.cfg["seq_max"],
    )

    tin = torch.tensor([tok_ids], dtype=torch.long, device=DEVICE)
    tpos = torch.tensor([pos], dtype=torch.long, device=DEVICE)
    tgram = torch.tensor([gram], dtype=torch.long, device=DEVICE)
    trole = torch.tensor([role], dtype=torch.long, device=DEVICE)
    tlang = torch.tensor([lang_list], dtype=torch.long, device=DEVICE)

    X_raw = model.encoder(tin, tpos, tgram, trole, tlang)
    X = (X_raw - model.mean_embed)[0]

    amb, s1, s2 = crystal.ambiguity_check(X)
    if amb and add_to_crystal:
        return {"text": f"【象歧义】top1={s1:.3f} top2={s2:.3f}", "ambiguous": True}

    Y_cont, Y_quant, Y_codes, _ = model.transition(X[None], beta)
    Y = Y_quant

    input_len = len(ids)
    L = Y.shape[1]
    pos_idx = torch.arange(L, device=DEVICE).unsqueeze(0)
    gen_mask = (pos_idx >= torch.tensor([input_len], device=DEVICE).unsqueeze(1)).float()

    out = model.decoder(Y, gen_mask)
    word_ids = out["word_logits"].argmax(-1)[0].cpu().tolist()
    role_ids = out["role_logits"].argmax(-1)[0].cpu().tolist()

    max_out = int(input_len * 1.5) + 2
    truncated = []
    repeat_count = 1
    prev_wid = -1
    for wid in word_ids:
        if wid in (0, 2, 3):
            break
        if wid == prev_wid:
            repeat_count += 1
            if repeat_count >= 4:
                break
        else:
            repeat_count = 1
        truncated.append(wid)
        prev_wid = wid
        if len(truncated) >= max_out:
            break
    if len(truncated) >= 3:
        last3 = [vocab.id2char.get(w, '') for w in truncated[-3:]]
        if last3[0] == last3[1] == last3[2] and last3[0] in '了的在是也已矣也':
            truncated = truncated[:-2]

    if add_to_crystal:
        crystal.add(X)
    return {
        "text": vocab.decode(truncated),
        "word_ids": truncated,
        "role_ids": role_ids[:len(truncated)] if truncated else role_ids,
        "X_codes": Y_codes[0].cpu().tolist(),
    }


# =========================================================
# 评测
# =========================================================
def ngrams(s, n):
    return Counter(s[i:i+n] for i in range(len(s) - n + 1))


def overlap(a, b, n):
    if not a or not b:
        return 0.0
    ga, gb = ngrams(a, n), ngrams(b, n)
    if not ga or not gb:
        return 0.0
    return sum((ga & gb).values()) / max(len(ga), len(gb))


def token_acc(pred, exp):
    if not exp:
        return 0.0
    n = min(len(pred), len(exp))
    if n == 0:
        return 0.0
    return sum(1 for i in range(n) if pred[i] == exp[i]) / len(exp)


@torch.no_grad()
def evaluate(model, crystal, vocab, holdout_pairs, verbose=True):
    model.eval()
    rows = []
    for q, a in holdout_pairs:
        r = infer(model, crystal, q, vocab, add_to_crystal=False)
        pred = r["text"] if isinstance(r, dict) else r
        def self_rep(s, n=2):
            if len(s) < n + 1:
                return 0.0
            grams = [s[i:i+n] for i in range(len(s)-n+1)]
            if len(set(grams)) == len(grams):
                return 0.0
            c = Counter(grams)
            return sum(v - 1 for v in c.values() if v > 1) / len(grams)
        rows.append({
            "in": q, "exp": a, "got": pred,
            "tok": token_acc(pred, a),
            "rep2": overlap(pred, q, 2),
            "exp2": overlap(pred, a, 2),
            "self_rep2": self_rep(pred, 2),
        })

    if verbose and rows:
        n = len(rows)
        print(f"\n=== 评测 (n={n}) ===")
        print(f"tok_acc = {sum(r['tok'] for r in rows)/n:.3f}")
        print(f"rep_2g  = {sum(r['rep2'] for r in rows)/n:.3f}")
        print(f"exp_2g  = {sum(r['exp2'] for r in rows)/n:.3f}")
        print(f"self_rep2 = {sum(r['self_rep2'] for r in rows)/n:.3f}")
        char_hit = sum(len(set(r['got']) & set(r['exp'])) / max(len(set(r['exp'])), 1) for r in rows) / n
        print(f"char_hit_rate = {char_hit:.3f}")
        print("\n-- 前 5 条 --")
        for r in rows[:5]:
            print(f"[in] {r['in']}")
            print(f"[exp] {r['exp'][:30]}")
            print(f"[got] {r['got'][:30]}")
    return rows


# =========================================================
# 主训练
# =========================================================

# ============================================================
# === 来源模块: v25_xiang_patch.py
# ============================================================
import torch
import torch.nn as nn
import torch.nn.functional as F

def remap_tags_keep_pad_zero(gram_ids, role_ids, gram_none_id=0, role_none_id=0):
    new_gram = [1 if (g == 0 and gram_none_id == 0) else g + 1 for g in gram_ids]
    new_role = [1 if (r == 0 and role_none_id == 0) else r + 1 for r in role_ids]
    return new_gram, new_role

class PatchedVectorQuantizer(nn.Module):
    def __init__(self, codebook_size, dim):
        super().__init__()
        self.codebook_size = codebook_size
        self.dim = dim
        self.embedding = nn.Embedding(codebook_size, dim)
        self.embedding.weight.data.uniform_(-1.0 / codebook_size, 1.0 / codebook_size)
        self.register_buffer("usage", torch.zeros(codebook_size))

    def forward(self, x, beta, valid_mask=None):
        B, L, D = x.shape
        x_flat = x.reshape(-1, D)
        cb = self.embedding.weight
        d = (
            x_flat.pow(2).sum(1, keepdim=True)
            - 2.0 * (x_flat @ cb.t())
            + cb.pow(2).sum(1).unsqueeze(0)
        )
        idx = d.argmin(-1)
        quantized = cb[idx].reshape(B, L, D)

        if valid_mask is not None:
            m = valid_mask.reshape(-1).float()
        else:
            m = torch.ones(x_flat.shape[0], device=x.device, dtype=torch.float32)

        denom = m.sum().clamp_min(1.0)
        if self.training:
            with torch.no_grad():
                valid_idx = idx[m > 0.5]
                if valid_idx.numel() > 0:
                    self.usage += torch.bincount(valid_idx, minlength=self.codebook_size).float()

        cb_diff = ((quantized - x.detach()).pow(2).mean(-1) * m.reshape(B, L)).sum() / denom
        cm_diff = ((x - quantized.detach()).pow(2).mean(-1) * m.reshape(B, L)).sum() / denom
        vq_loss = cb_diff + beta * cm_diff
        q_st = x + (quantized - x).detach()
        return q_st, idx.reshape(B, L), vq_loss

    @torch.no_grad()
    def restart_dead_codes(self, x, thresh=0.5, valid_mask=None):
        dead = (self.usage < thresh).nonzero(as_tuple=True)[0]
        if len(dead) == 0:
            self.usage.zero_()
            return 0
        flat = x[valid_mask.bool()].reshape(-1, self.dim) if valid_mask is not None else x.reshape(-1, self.dim)
        if flat.shape[0] == 0:
            return 0
        picks = torch.randint(0, flat.shape[0], (len(dead),), device=flat.device)
        self.embedding.weight.data[dead] = flat[picks].detach()
        self.usage.zero_()
        return len(dead)

def query_top1_xiang(crystal_bank, q_seq):
    if crystal_bank is None or not getattr(crystal_bank, "bank", None):
        return torch.zeros(q_seq.shape[-1], device=q_seq.device, dtype=q_seq.dtype)
    q_norm = F.normalize(q_seq.detach().float(), p=2, dim=-1)
    best_sim, best_vec = -1e9, None
    for b in crystal_bank.bank:
        b_t = b.to(q_seq.device, dtype=q_seq.dtype)
        ml = min(q_norm.shape[0], b_t.shape[0])
        if ml <= 0:
            continue
        sim = float(F.cosine_similarity(q_norm[:ml].unsqueeze(0), b_t[:ml].unsqueeze(0), dim=-1).mean())
        if sim > best_sim:
            best_sim, best_vec = sim, b_t.mean(dim=0)
    return best_vec if best_vec is not None else torch.zeros(q_seq.shape[-1], device=q_seq.device, dtype=q_seq.dtype)

class XiangGuidedDecoder(nn.Module):
    def __init__(self, cfg, num_pos, num_gram, num_roles, multi_scale_cls):
        super().__init__()
        dim = cfg["dim"]
        self.dim = dim
        self.depth = cfg["hier_depth"]
        self.multi_scale = multi_scale_cls(dim, n_layers=cfg["ms_n_layers"])
        self.unpool_projs = nn.ModuleList([nn.Linear(dim, dim) for _ in range(max(self.depth - 1, 1))])
        self.micro_fuse = nn.Sequential(nn.Linear(dim * 2, dim), nn.LayerNorm(dim), nn.GELU())
        self.macro_to_gamma = nn.Linear(dim * 2, dim)
        self.macro_to_beta = nn.Linear(dim * 2, dim)
        self.gen_embed = nn.Parameter(torch.zeros(dim))
        self.role_head = nn.Linear(dim, num_roles)
        self.word_head = nn.Linear(dim, cfg["vocab_size"])
        self.role_bias = nn.Embedding(num_roles, cfg["vocab_size"])
        self.pos_head = nn.Linear(dim, num_pos)
        self.gram_head = nn.Linear(dim, num_gram)

    def _expand_micro_xiang(self, x_levels, target_len):
        if not x_levels:
            return torch.zeros((1, target_len, self.dim), device=self.gen_embed.device)
        cur = x_levels[-1]
        for lvl_idx in range(len(x_levels) - 2, -1, -1):
            proj_idx = min(lvl_idx, len(self.unpool_projs) - 1)
            up = F.interpolate(cur.transpose(1, 2), size=x_levels[lvl_idx].shape[1], mode="nearest").transpose(1, 2)
            cur = self.unpool_projs[proj_idx](up) + x_levels[lvl_idx]
        if cur.shape[1] != target_len:
            cur = F.interpolate(cur.transpose(1, 2), size=target_len, mode="nearest").transpose(1, 2)
        return cur

    def forward(self, Y, x_levels, crystal_vec=None, gen_mask=None):
        B, L, D = Y.shape
        micro_x = self._expand_micro_xiang(x_levels, L)
        h = self.multi_scale(self.micro_fuse(torch.cat([Y, micro_x], dim=-1)))
        if gen_mask is not None:
            h = h + gen_mask.unsqueeze(-1) * self.gen_embed
        macro_x = x_levels[-1].mean(dim=1) if x_levels else Y.mean(dim=1)
        if crystal_vec is None:
            crystal_vec = torch.zeros_like(macro_x)
        macro_ctx = torch.cat([macro_x, crystal_vec], dim=-1)
        gamma = 0.5 * torch.tanh(self.macro_to_gamma(macro_ctx)).unsqueeze(1)
        beta = 0.5 * torch.tanh(self.macro_to_beta(macro_ctx)).unsqueeze(1)
        h_guided = h * (1.0 + gamma) + beta
        role_logits = self.role_head(h_guided)
        role_soft = F.softmax(role_logits, dim=-1)
        role_bias_w = F.dropout(self.role_bias.weight, p=0.3) if self.training else self.role_bias.weight
        bias = 0.5 * torch.tanh(torch.einsum("blr,rv->blv", role_soft, role_bias_w) * 2.0)
        return {
            "role_logits": role_logits,
            "word_logits": self.word_head(h_guided) + bias,
            "pos_logits": self.pos_head(h_guided),
            "gram_logits": self.gram_head(h_guided),
            "h_guided": h_guided,
        }


# ============================================================
# === 来源模块: run_v25_xiang_exp.py
# ============================================================
import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F



# 1. 扩展 GRAM / ROLE 类别数（为 NONE 独立留出索引 1，PAD 仍为 0）
NUM_GRAM_V2 = NUM_GRAM + 1
NUM_ROLES_V2 = NUM_ROLES + 1

class PatchedTransition(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        dim = cfg["dim"]
        self.multi_scale = MultiScaleConv(dim, n_layers=cfg["ms_n_layers"])
        self.pointwise = nn.Sequential(
            nn.Linear(dim, dim * 2), nn.LayerNorm(dim * 2), nn.GELU(),
            nn.Linear(dim * 2, dim), nn.LayerNorm(dim),
        )
        self.vq = PatchedVectorQuantizer(cfg["codebook_size"], dim)

    def forward(self, X, beta, valid_mask=None):
        mixed = self.multi_scale(X)
        delta = self.pointwise(mixed)
        Y_cont = X + torch.tanh(delta)
        Y_quant, Y_codes, vq_loss = self.vq(Y_cont, beta, valid_mask=valid_mask)
        return Y_cont, Y_quant, Y_codes, vq_loss

class XiangModelV25Patched(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.encoder = StructXiangEncoder(cfg)
        self.encoder.gram_emb = nn.Embedding(NUM_GRAM_V2, cfg["dim"])
        self.encoder.role_emb = nn.Embedding(NUM_ROLES_V2, cfg["dim"])
        self.hier = HierPooling(cfg, cfg["hier_depth"])
        self.transition = PatchedTransition(cfg)
        self.decoder = XiangGuidedDecoder(
            cfg, NUM_POS, NUM_GRAM_V2, NUM_ROLES_V2, MultiScaleConv
        )
        self.uncert = UncertaintyWeight(6)
        self.register_buffer("mean_embed", torch.zeros(cfg["dim"]))

    def set_mean_embed(self, v):
        self.mean_embed.copy_(v)

    def forward(self, in_tok, in_pos, in_gram, in_role, in_lang,
                out_tok, out_pos, out_gram, out_role, beta, crystal=None):
        B, L = in_tok.shape
        valid_mask = (in_tok != 0)
        X_raw = self.encoder(in_tok, in_pos, in_gram, in_role, in_lang)
        X = X_raw - self.mean_embed
        X_levels, X_recons = self.hier(X)
        Y_cont, Y_quant, Y_codes, vq_loss = self.transition(X, beta, valid_mask=valid_mask)

        crystal_vecs = []
        for b in range(B):
            crystal_vecs.append(query_top1_xiang(crystal, X[b]))
        crystal_vec = torch.stack(crystal_vecs, dim=0)

        input_lens = valid_mask.sum(dim=1)
        pos_idx = torch.arange(L, device=Y_quant.device).unsqueeze(0)
        gen_mask = (pos_idx >= input_lens.unsqueeze(1)).float()
        out = self.decoder(Y_quant, X_levels, crystal_vec=crystal_vec, gen_mask=gen_mask)

        loss_word = F.cross_entropy(
            out["word_logits"].reshape(-1, self.cfg["vocab_size"]),
            out_tok.reshape(-1), ignore_index=0,
        )
        loss_pos = F.cross_entropy(
            out["pos_logits"].reshape(-1, NUM_POS),
            out_pos.reshape(-1), ignore_index=0,
        )
        loss_gram = F.cross_entropy(
            out["gram_logits"].reshape(-1, NUM_GRAM_V2),
            out_gram.reshape(-1), ignore_index=0,
        )
        loss_role = F.cross_entropy(
            out["role_logits"].reshape(-1, NUM_ROLES_V2),
            out_role.reshape(-1), ignore_index=0,
        )
        loss_hier = compute_hier_loss(X_levels, X_recons, valid_mask)
        losses = [loss_word, loss_pos, loss_gram, loss_role, loss_hier, vq_loss]
        total = self.uncert(losses)
        return total, losses, {"X": X, "Y_cont": Y_cont, "Y_codes": Y_codes, "out": out}

def map_sample_tags(sample):
    tok_ids, pos, gram, role, lang_list = sample
    g2, r2 = remap_tags_keep_pad_zero(gram, role)
    return tok_ids, pos, g2, r2, lang_list

# ============================================================
# === 来源模块: run_v25_prior_exp.py
# ============================================================
import os
import sys
import math
from collections import Counter
import torch
import torch.nn as nn




def build_lexicon_prior(train_pairs, vocab, top_k=512, scale=2.0):
    """构造字符先验 + 稀疏双字边表，避免在端侧分配 vocab_size² 的稠密矩阵。"""
    char_cnt = Counter()
    bigram_cnt = Counter()
    for q, a in train_pairs:
        for txt in (q, a):
            if not txt:
                continue
            char_cnt.update(txt)
            for i in range(len(txt) - 1):
                bigram_cnt[(txt[i], txt[i + 1])] += 1

    prior = torch.zeros(vocab.vocab_size, dtype=torch.float32)
    common_chars = [
        c for c, _ in char_cnt.most_common(top_k)
        if c not in "，。！？、；：“”‘’（）—…\n\r\t "
    ]
    if common_chars:
        max_c = max(char_cnt[c] for c in common_chars)
        for c in common_chars:
            wid = vocab.char2id.get(c)
            if wid is not None:
                prior[wid] += 0.35 * scale * (
                    math.log1p(char_cnt[c]) / max(math.log1p(max_c), 1e-6)
                )

    edges = []
    top_bi = [(pair, cnt) for pair, cnt in bigram_cnt.most_common(top_k * 2) if cnt >= 2]
    if top_bi:
        max_b = max(cnt for _, cnt in top_bi)
        for (c1, c2), cnt in top_bi:
            w1, w2 = vocab.char2id.get(c1), vocab.char2id.get(c2)
            if w1 is None or w2 is None:
                continue
            val = scale * (math.log1p(cnt) / max(math.log1p(max_b), 1e-6))
            prior[w1] += 0.25 * val
            prior[w2] += 0.35 * val
            edges.append((w1, w2, val))
    trans_edges = torch.tensor(edges, dtype=torch.float32).reshape(-1, 3)
    return prior, trans_edges



class PriorGuidedModel(nn.Module):
    """
    先内嵌词组/搭配先验偏置，随训练步数逐步松绑（先死记，后松绑）
    """
    def __init__(self, inner_model, char_prior, trans_bias, max_steps=300):
        super().__init__()
        self.inner = inner_model
        self.cfg = inner_model.cfg
        self.register_buffer("char_prior", char_prior)
        self.register_buffer("trans_bias", trans_bias)
        # 可学习的先验门控（初始约 0.85，训练中可被梯度调节，且随步数逐步衰减以“松绑”）
        self.prior_logit = nn.Parameter(torch.tensor(1.7))
        self.max_steps = max(max_steps, 1)

    @property
    def mean_embed(self):
        return self.inner.mean_embed

    def set_mean_embed(self, v):
        self.inner.set_mean_embed(v)

    @property
    def encoder(self):
        return self.inner.encoder

    @property
    def hier(self):
        return self.inner.hier

    @property
    def transition(self):
        return self.inner.transition

    @property
    def decoder(self):
        return self.inner.decoder

    def prior_decay(self, step):
        # 前 60% 步数保持较强记忆先验，后 40% 逐步松绑交给结构与语境
        ratio = min(max(step / self.max_steps, 0.0), 1.0)
        if ratio <= 0.6:
            return 1.0
        return max(0.25, 1.0 - 0.75 * ((ratio - 0.6) / 0.4))

    def _apply_prior_to_logits(self, word_logits, in_tok, step):
        gate = torch.sigmoid(self.prior_logit) * self.prior_decay(step)
        out_logits = word_logits + gate * self.char_prior.unsqueeze(0).unsqueeze(0)

        B, L, V = out_logits.shape
        if L > 1 and self.trans_bias.numel() > 0:
            prev_tok = in_tok[:, :-1].clamp(min=0, max=V - 1)
            # 兼容旧检查点的稠密矩阵；新版本使用 [prev_id,next_id,bias] 稀疏边表。
            if self.trans_bias.ndim == 2 and tuple(self.trans_bias.shape) == (V, V):
                pair_boost = self.trans_bias[prev_tok]
                out_logits = torch.cat([
                    out_logits[:, :1, :],
                    out_logits[:, 1:, :] + 0.5 * gate * pair_boost,
                ], dim=1)
            elif self.trans_bias.ndim == 2 and self.trans_bias.shape[-1] == 3:
                edges = self.trans_bias
                prev_ids = edges[:, 0].long().clamp(0, V - 1)
                next_ids = edges[:, 1].long().clamp(0, V - 1)
                values = edges[:, 2].to(dtype=out_logits.dtype)
                hits = (prev_tok.unsqueeze(-1) == prev_ids.view(1, 1, -1)).to(out_logits.dtype)
                hits = hits * values.view(1, 1, -1) * (0.5 * gate)
                pair_delta = torch.zeros_like(out_logits[:, 1:, :])
                scatter_ids = next_ids.view(1, 1, -1).expand(B, L - 1, -1)
                pair_delta.scatter_add_(2, scatter_ids, hits)
                out_logits = torch.cat([
                    out_logits[:, :1, :],
                    out_logits[:, 1:, :] + pair_delta,
                ], dim=1)
        return out_logits, gate

    def forward(self, in_tok, in_pos, in_gram, in_role, in_lang,
                out_tok, out_pos, out_gram, out_role, beta, crystal=None, step=0):
        total, losses, info = self.inner(
            in_tok, in_pos, in_gram, in_role, in_lang,
            out_tok, out_pos, out_gram, out_role, beta, crystal=crystal,
        )
        guided_logits, gate = self._apply_prior_to_logits(info["out"]["word_logits"], in_tok, step)
        info["out"]["word_logits"] = guided_logits

        # 重新计算带先验引导后的 word loss，并替换总损失里的 word 项
        loss_word_new = nn.functional.cross_entropy(
            guided_logits.reshape(-1, self.cfg["vocab_size"]),
            out_tok.reshape(-1), ignore_index=0,
        )
        new_losses = [loss_word_new] + list(losses[1:])
        new_total = self.inner.uncert(new_losses)
        info["prior_gate"] = float(gate.detach().item())
        return new_total, new_losses, info


# ============================================================
# === 来源模块: xiang_v25_unified.py
# ============================================================
import argparse
import os
import sys
from collections import deque
import torch
import torch.nn as nn
import torch.nn.functional as F




CAUSAL_CUES = set("因为所以虽但然则故乃且而随致令使因由")
PUNCT_SET = set("，。！？、；：“”‘’（）—…,.!?;:·")

# 内置意图/转折种子句：各历史入口建表时口径不一（有的并入、有的漏），导致词表漂移。
# 单文件统一在此收集，建表时一律并入词表，保证任何入口重建出的字符集合一致。
INTENT_SEED_TEXTS = [
    # NOD（点头/同意）
    "对，没错", "同意，可以继续", "好，照这个方向做", "行，赞成",
    "对，没错，同意继续", "好，照做，可行推进", "行，没问题，按计划执行",
    # SHAKE（摇头/反对）
    "不对，不是这个意思", "不行，停下来", "算了，不要这样", "错，反对",
    "不行，停下来，叫停", "算了，不要，否决反对",
    # STREAM（转折跟随）
    "虽然外面乌云密布，但方案可行，继续推进", "等等，刚才那个判断不对，先叫停，不要急",
    "重新核对后没问题了，可以按原计划执行", "不行，突然出现新情况，这个决定必须否决",
    "折中一下也行，先小步试探，同意",
    # u_intent 种子对
    "对，没错，方案可行", "同意继续推进，按计划执行。", "好，照做，没问题",
    "可以开始，稳步落实。", "先叫停，不要急着推进。", "不行，必须否决",
    "暂时停下来，重新核对。",
    # extra_labeled 折中/转折
    "虽然有顾虑，但可以继续推进", "先叫停，不要急着执行", "突然出现新情况，必须否决",
]


def get_punct_ids(vocab):
    return {wid for ch, wid in vocab.char2id.items() if ch in PUNCT_SET}


# ==========================================
# 1. 记忆概念树（大象原型 + 小象局部条目）
# ==========================================
class ConceptNode:
    def __init__(self, cid: int, name: str, dim: int, max_items: int = 64):
        self.cid = cid
        self.name = name
        self.dim = dim
        self.max_items = max_items
        self.proto = torch.zeros(dim, dtype=torch.float32)
        self.count = 0
        self.items = []
        self.item_meta = []

    @torch.no_grad()
    def add_item(self, x_seq: torch.Tensor, metadata=None):
        x_cpu = F.normalize(x_seq.detach().cpu().float(), p=2, dim=-1)
        sent_vec = F.normalize(x_cpu.mean(dim=0), p=2, dim=0)
        if self.count == 0:
            self.proto = sent_vec
        else:
            alpha = min(0.2, 1.0 / (self.count + 1))
            self.proto = F.normalize((1.0 - alpha) * self.proto + alpha * sent_vec, p=2, dim=0)
        self.count += 1
        self.items.append(x_cpu)
        self.item_meta.append(dict(metadata or {}))
        if len(self.items) > self.max_items:
            self.items.pop(0)
            self.item_meta.pop(0)

    def export_state(self):
        return {
            "cid": self.cid,
            "name": self.name,
            "dim": self.dim,
            "max_items": self.max_items,
            "proto": self.proto,
            "count": self.count,
            "items": self.items,
            "item_meta": self.item_meta,
        }

    def load_state(self, st: dict):
        self.name = st.get("name", self.name)
        self.proto = st["proto"].cpu().float()
        self.count = int(st.get("count", 0))
        self.items = [it.cpu().float() for it in st.get("items", [])][-self.max_items:]
        self.item_meta = list(st.get("item_meta", [{} for _ in self.items]))[-self.max_items:]
        if len(self.item_meta) < len(self.items): self.item_meta = ([{}] * (len(self.items)-len(self.item_meta))) + self.item_meta


class ConceptMemoryTree:
    def __init__(self, dim: int, max_items_per_node: int = 64):
        self.dim = dim
        self.max_items_per_node = max_items_per_node
        self.nodes = {
            i: ConceptNode(i, f"lang{i//2}_" + ("short" if i % 2 == 0 else "long"), dim, max_items_per_node)
            for i in range(8)
        }

    def route_cid(self, lang_val: int, valid_len: int) -> int:
        lang = max(0, min(int(lang_val), 3))
        is_long = 1 if int(valid_len) >= 12 else 0
        return lang * 2 + is_long

    @torch.no_grad()
    def record(self, x_seq: torch.Tensor, lang_val: int, valid_len: int, metadata=None):
        if valid_len <= 0:
            return
        cid = self.route_cid(lang_val, valid_len)
        self.nodes[cid].add_item(x_seq[:valid_len], metadata=metadata)

    @torch.no_grad()
    def retrieve(self, x_seq: torch.Tensor, lang_val: int, valid_len: int, device):
        cid = self.route_cid(lang_val, max(valid_len, 1))
        node = self.nodes[cid]
        if node.count == 0 or not node.items:
            z = torch.zeros(self.dim, device=device, dtype=torch.float32)
            return z, z, node.name, cid
        q = F.normalize(x_seq[:max(valid_len, 1)].detach().float(), p=2, dim=-1)
        best_sim = -1e9
        best_item = None
        for it in node.items:
            it_d = it.to(device)
            ml = min(q.shape[0], it_d.shape[0])
            if ml <= 0:
                continue
            sim = float(F.cosine_similarity(q[:ml].unsqueeze(0), it_d[:ml].unsqueeze(0), dim=-1).mean())
            if sim > best_sim:
                best_sim = sim
                best_item = it_d.mean(dim=0)
        proto_vec = node.proto.to(device)
        mem_vec = best_item if best_item is not None else proto_vec
        return proto_vec, mem_vec, node.name, cid

    def export_state(self):
        return {cid: n.export_state() for cid, n in self.nodes.items()}

    def load_state(self, st: dict):
        for cid, n_st in st.items():
            cid_int = int(cid)
            if cid_int in self.nodes:
                self.nodes[cid_int].load_state(n_st)


# ==========================================
# 2. 细节记忆槽 + 前文上下文槽
# ==========================================
class DetailMemoryBank:
    def __init__(self, dim: int, num_nodes: int = 4, top_k_slots: int = 4, max_entries_per_node: int = 48):
        self.dim = dim
        self.num_nodes = num_nodes
        self.top_k_slots = top_k_slots
        self.max_entries = max_entries_per_node
        self.slots = {cid: [] for cid in range(num_nodes)}
        self.slot_meta = {cid: [] for cid in range(num_nodes)}
        self.token_bag = {cid: {} for cid in range(num_nodes)}

    @torch.no_grad()
    def record_detail(self, cid: int, x_seq: torch.Tensor, tok_seq: torch.Tensor, valid_len: int, punct_ids: set, metadata=None):
        if valid_len <= 0:
            return
        x_valid = x_seq[:valid_len].detach().float()
        norms = x_valid.norm(dim=-1)
        k = min(self.top_k_slots, x_valid.shape[0])
        _, top_idx = torch.topk(norms, k=k, largest=True)
        picked = F.normalize(x_valid[top_idx], p=2, dim=-1).cpu()
        if k < self.top_k_slots:
            pad = torch.zeros((self.top_k_slots - k, self.dim), dtype=torch.float32)
            picked = torch.cat([picked, pad], dim=0)

        bucket = self.slots.setdefault(cid, [])
        meta_bucket = self.slot_meta.setdefault(cid, [])
        bucket.append(picked)
        meta_bucket.append(dict(metadata or {}))
        if len(bucket) > self.max_entries:
            bucket.pop(0)
            if meta_bucket: meta_bucket.pop(0)

        tbag = self.token_bag.setdefault(cid, {})
        for wid in tok_seq[:valid_len].detach().cpu().tolist():
            if wid > 3 and wid not in punct_ids:
                tbag[wid] = tbag.get(wid, 0) + 1

    @torch.no_grad()
    def retrieve_detail(self, cid: int, x_seq: torch.Tensor, valid_len: int, vocab_size: int, device):
        detail_vec = torch.zeros(self.dim, dtype=torch.float32, device=device)
        detail_bias = torch.zeros(vocab_size, dtype=torch.float32, device=device)

        bucket = self.slots.get(cid, [])
        if bucket and valid_len > 0:
            q_mean = F.normalize(x_seq[:valid_len].detach().float().mean(dim=0), p=2, dim=0)
            best_sim = -1e9
            best_vec = None
            for slot_mat in bucket:
                m = slot_mat.to(device)
                valid_rows = m[m.norm(dim=-1) > 1e-5]
                if valid_rows.shape[0] == 0:
                    continue
                sims = F.cosine_similarity(q_mean.unsqueeze(0), valid_rows, dim=-1)
                s_val, s_idx = sims.max(dim=0)
                if float(s_val.item()) > best_sim:
                    best_sim = float(s_val.item())
                    best_vec = valid_rows[int(s_idx.item())]
            if best_vec is not None:
                detail_vec = best_vec

        tbag = self.token_bag.get(cid, {})
        if tbag:
            top_pairs = sorted(tbag.items(), key=lambda kv: kv[1], reverse=True)[:16]
            max_c = max(c for _, c in top_pairs)
            for wid, cnt in top_pairs:
                if 0 <= wid < vocab_size:
                    detail_bias[wid] += 0.35 * (cnt / max(max_c, 1))

        return detail_vec, detail_bias

    def export_state(self):
        return {
            "slots": {int(k): [m.cpu().float() for m in v] for k, v in self.slots.items()},
            "slot_meta": {int(k): list(v) for k, v in self.slot_meta.items()},
            "token_bag": {int(k): dict(v) for k, v in self.token_bag.items()},
        }

    def load_state(self, st: dict):
        for k, v in st.get("slots", {}).items():
            self.slots[int(k)] = [m.cpu().float() for m in v][-self.max_entries:]
        for k, v in st.get("slot_meta", {}).items():
            self.slot_meta[int(k)] = list(v)[-self.max_entries:]
        for cid, mats in self.slots.items():
            metas = self.slot_meta.setdefault(cid, [])
            if len(metas) < len(mats): self.slot_meta[cid] = ([{}] * (len(mats)-len(metas))) + metas
        for k, v in st.get("token_bag", {}).items():
            self.token_bag[int(k)] = {int(wk): int(wv) for wk, wv in v.items()}


class PrevContextSlot:
    def __init__(self, dim: int, decay: float = 0.55):
        self.dim = dim
        self.decay = decay
        self.state = torch.zeros(dim, dtype=torch.float32)

    def reset(self):
        self.state.zero_()

    @torch.no_grad()
    def update(self, x_batch: torch.Tensor, valid_lens: torch.Tensor):
        sent_vecs = []
        for b in range(x_batch.shape[0]):
            vl = max(int(valid_lens[b].item()), 1)
            v = F.normalize(x_batch[b, :vl].detach().float().mean(dim=0), p=2, dim=0).cpu()
            sent_vecs.append(v)
        if sent_vecs:
            cur_mean = F.normalize(torch.stack(sent_vecs, dim=0).mean(dim=0), p=2, dim=0)
            if float(self.state.norm()) < 1e-5:
                self.state = cur_mean
            else:
                self.state = F.normalize(self.decay * self.state + (1.0 - self.decay) * cur_mean, p=2, dim=0)

    def get(self, device) -> torch.Tensor:
        return self.state.to(device)


# ==========================================
# 3. 因果图 + 阶段演化 + 接力与句读规矩
# ==========================================
class CausalStructureGraph:
    def __init__(self, num_roles: int = 16):
        self.num_roles = num_roles
        self.role_trans = torch.ones((num_roles, num_roles), dtype=torch.float32) * 0.1
        self.cue_token_ids = set()
        self.evidence_refs = {}  # evidence_id -> canonical object/stage refs
        self.causal_edges = {}  # edge_id -> candidate edge sharing evidence_id

    def register_cues(self, vocab):
        self.cue_token_ids = {wid for ch, wid in vocab.char2id.items() if ch in CAUSAL_CUES}

    @torch.no_grad()
    def observe_batch(self, role_tensor: torch.Tensor):
        B, L = role_tensor.shape
        for b in range(B):
            r_seq = role_tensor[b].tolist()
            for t in range(L - 1):
                r1 = int(r_seq[t])
                r2 = int(r_seq[t + 1])
                if 0 < r1 < self.num_roles and 0 < r2 < self.num_roles:
                    self.role_trans[r1, r2] += 1.0

    def sync_evidence(self, unified_memory, evidence_id):
        rec = unified_memory.evidence.get(evidence_id)
        if not rec: return
        self.evidence_refs[evidence_id] = {"object_id": rec["object_id"], "stage_id": rec["stage_id"], "concept_id": rec["concept_id"]}
        for edge_id, edge in unified_memory.causal_edges.items():
            if edge.get("source_evidence_id") == evidence_id:
                self.causal_edges[edge_id] = dict(edge)

    def transition_bonus(self, prev_role: int, vocab_size: int, device) -> torch.Tensor:
        bonus = torch.zeros(vocab_size, dtype=torch.float32, device=device)
        if 0 < prev_role < self.num_roles:
            probs = F.softmax(torch.log(self.role_trans[prev_role].to(device) + 1e-6), dim=-1)
            coherence_strength = float(probs.max().item())
            for wid in self.cue_token_ids:
                if 0 <= wid < vocab_size:
                    bonus[wid] += 0.25 * coherence_strength
        return bonus

    def export_state(self):
        return {"role_trans": self.role_trans.cpu().float(),
                "evidence_refs": dict(self.evidence_refs), "causal_edges": dict(self.causal_edges)}

    def load_state(self, st: dict):
        if "role_trans" in st:
            self.role_trans = st["role_trans"].cpu().float()
        self.evidence_refs = dict(st.get("evidence_refs", {}))
        self.causal_edges = dict(st.get("causal_edges", {}))


class StageEvolutionController:
    def __init__(self, cycle_steps: int = 300):
        self.cycle_steps = max(int(cycle_steps), 1)
        self.loss_window = deque(maxlen=25)
        self._last_stage = None

    def observe_loss(self, word_loss_val: float):
        if 0.0 < word_loss_val < 50.0:
            self.loss_window.append(float(word_loss_val))

    def quality_threshold(self) -> float:
        if len(self.loss_window) < 5:
            return 5.5
        s = sorted(self.loss_window)
        return s[int(0.6 * (len(s) - 1))]

    def state(self, step: int) -> dict:
        # 超过 cycle_steps 续训时，保持演化期（S3）稳态推进，避免突变
        if step >= self.cycle_steps:
            stage_id = 3
            stage_name = "S3:演化(Evolve)"
            prior_scale = 0.20
            allow_write = True
            mem_weight = 0.90
            vq_beta = 0.15
            restart_interval = 80
        else:
            ratio = min(max(step / self.cycle_steps, 0.0), 1.0)
            if ratio < 0.35:
                sub = ratio / 0.35
                stage_id = 1
                stage_name = "S1:铭记(Memorize)"
                prior_scale = 1.0 - 0.15 * sub
                allow_write = False
                mem_weight = 0.0
                vq_beta = 0.25
                restart_interval = 20
            elif ratio < 0.75:
                sub = (ratio - 0.35) / 0.40
                stage_id = 2
                stage_name = "S2:拼构(Compose)"
                prior_scale = 0.85 - 0.45 * sub
                allow_write = True
                mem_weight = 0.60 * sub
                vq_beta = 0.20
                restart_interval = 40
            else:
                sub = (ratio - 0.75) / 0.25
                stage_id = 3
                stage_name = "S3:演化(Evolve)"
                prior_scale = 0.40 - 0.20 * sub
                allow_write = True
                mem_weight = 0.60 + 0.30 * sub
                vq_beta = 0.15
                restart_interval = 80

        changed = (stage_name != self._last_stage)
        self._last_stage = stage_name
        return {
            "stage_id": stage_id,
            "stage_name": stage_name,
            "changed": changed,
            "prior_scale": prior_scale,
            "allow_write": allow_write,
            "mem_weight": mem_weight,
            "vq_beta": vq_beta,
            "restart_interval": restart_interval,
        }


# ============================================================
# 全局-段间核心：可学习寻址软加权记忆 + 段间 SSM 扫描 + 门控回流
# （非 QKV 自注意力：检索式软加权聚合 + 线性状态空间段间扫描）
# ============================================================
class SegmentSSM(nn.Module):
    """轻量选择性线性状态空间扫描：跨样本段向量流维护 K 个状态槽（D 多状态）。
    h_t[s] = a[s]·h_{t-1}[s] + Δ[s]·(B[s]·x_t) ;  y = out_proj(⊕_s C[s]·h_t[s])
    A 用对数参数化保证稳定衰减，状态递推 detach 切断历史图，端侧友好。"""

    def __init__(self, dim: int, slots: int = 2):
        super().__init__()
        self.dim = dim
        self.slots = max(1, slots)
        self.A_log = nn.Parameter(torch.log(torch.full((self.slots, dim), 0.9)))
        self.B = nn.Parameter(torch.randn(self.slots, dim, dim) * 0.05)
        self.C = nn.Parameter(torch.randn(self.slots, dim, dim) * 0.05)
        self.delta = nn.Parameter(torch.ones(self.slots, dim) * 0.5)
        self.out_proj = nn.Linear(self.slots * dim, dim)
        self.register_buffer("h", torch.zeros(self.slots, dim))
        self.last_metadata = {}

    def reset(self):
        self.h.zero_()
        self.last_metadata = {}

    def step(self, x: torch.Tensor, metadata=None) -> torch.Tensor:
        if metadata is not None: self.last_metadata = dict(metadata)
        a = torch.exp(-torch.exp(self.A_log)).clamp(0.0, 1.0)
        d = torch.sigmoid(self.delta)
        # 历史状态 detach 切断跨 batch 图；当前步新状态 h_new 保留梯度，
        # 使 B/delta/A_log/C 均可回传；buffer 只存 detach 副本供下一步与落盘。
        h_prev = self.h.detach().clone()
        bx = torch.einsum("sij,j->si", self.B, x)
        h_new = a * h_prev + d * bx
        self.h = h_new.detach().clone()
        y = torch.einsum("sij,sj->si", self.C, h_new)
        return self.out_proj(y.reshape(-1))

    def forward(self, x: torch.Tensor, metadata=None) -> torch.Tensor:
        return self.step(x, metadata=metadata)

    def export_state(self):
        return {"h": self.h.cpu().float(), "last_metadata": dict(self.last_metadata)}

    def load_state(self, sd: dict):
        self.h = sd["h"].to(self.h.device).float()
        self.last_metadata = dict(sd.get("last_metadata", {}))


class SoftMemoryBank(nn.Module):
    """可学习寻址的软加权记忆聚合（检索式，非自注意力）。
    query/key/value 投影后按投影空间相似度温度软加权聚合条目；
    条目以 detach 张量栈按槽位 FIFO 维护，聚合权重与投影参数可回传梯度。"""

    def __init__(self, dim: int, num_slots: int = 4, capacity: int = 64):
        super().__init__()
        self.dim = dim
        self.num_slots = num_slots
        self.capacity = capacity
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.temperature = nn.Parameter(torch.tensor(1.0))
        self._keys = [[] for _ in range(num_slots)]
        self._vals = [[] for _ in range(num_slots)]
        self._meta = [[] for _ in range(num_slots)]

    def write(self, slot: int, vec: torch.Tensor, metadata=None):
        if slot < 0 or slot >= self.num_slots:
            return
        v = vec.detach().float().cpu()
        self._keys[slot].append(v)
        self._vals[slot].append(v)
        self._meta[slot].append(dict(metadata or {}))
        if len(self._keys[slot]) > self.capacity:
            self._keys[slot].pop(0)
            self._vals[slot].pop(0)
            self._meta[slot].pop(0)

    def forward(self, query: torch.Tensor, slot: int) -> torch.Tensor:
        keys = self._keys[slot] if 0 <= slot < self.num_slots else []
        if not keys:
            return torch.zeros(self.dim, device=query.device, dtype=query.dtype)
        q = self.q_proj(query)
        # 记忆条目常驻 CPU；先搬到 query 所在设备，再执行可学习投影。
        keys_t = [kk.to(device=query.device, dtype=query.dtype) for kk in keys]
        vals_t = [vv.to(device=query.device, dtype=query.dtype) for vv in self._vals[slot]]
        k = torch.stack([self.k_proj(kk.unsqueeze(0)).squeeze(0) for kk in keys_t], dim=0)
        v = torch.stack([self.v_proj(vv.unsqueeze(0)).squeeze(0) for vv in vals_t], dim=0)
        sim = (k @ q) / (self.dim ** 0.5)
        w = torch.softmax(sim / self.temperature.clamp(min=0.1), dim=0)
        return w @ v

    def export_state(self):
        return {"keys": [list(x) for x in self._keys], "vals": [list(x) for x in self._vals], "meta": [list(x) for x in self._meta]}

    def load_state(self, sd: dict):
        keys = [list(x)[-self.capacity:] for x in sd.get("keys", [])[:self.num_slots]]
        vals = [list(x)[-self.capacity:] for x in sd.get("vals", [])[:self.num_slots]]
        self._keys = (keys + [[] for _ in range(self.num_slots)])[:self.num_slots]
        self._vals = (vals + [[] for _ in range(self.num_slots)])[:self.num_slots]
        meta = [list(x)[-self.capacity:] for x in sd.get("meta", [])[:self.num_slots]]
        self._meta = (meta + [[] for _ in range(self.num_slots)])[:self.num_slots]
        # 保证 key/value 对齐，损坏或旧版不完整条目直接丢弃尾部。 
        for i in range(self.num_slots):
            n = min(len(self._keys[i]), len(self._vals[i]))
            self._keys[i], self._vals[i] = self._keys[i][:n], self._vals[i][:n]
            self._meta[i] = (self._meta[i] + [{} for _ in range(n)])[:n]

    def reset(self):
        self._keys = [[] for _ in range(self.num_slots)]
        self._vals = [[] for _ in range(self.num_slots)]
        self._meta = [[] for _ in range(self.num_slots)]


class TransientState(nn.Module):
    """② 短时可微分状态：本轮连续对话传递，参与本轮 loss；状态滚动 detach，
    投影参数可回传梯度。区别于长期库：不做固化沉淀，reset_short 即清空。"""

    def __init__(self, dim: int, num_slots: int = 4, decay: float = 0.5):
        super().__init__()
        self.dim = dim
        self.num_slots = num_slots
        self.decay = decay
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.temperature = nn.Parameter(torch.tensor(1.0))
        self._state = [torch.zeros(dim) for _ in range(num_slots)]
        self._meta = [{} for _ in range(num_slots)]

    def write(self, slot: int, vec: torch.Tensor, metadata=None):
        if slot < 0 or slot >= self.num_slots:
            return
        v = vec.detach().float().cpu()
        if metadata is not None: self._meta[slot] = dict(metadata)
        if self._state[slot].norm() < 1e-5:
            self._state[slot] = v.clone()
        else:
            self._state[slot] = F.normalize(
                self.decay * self._state[slot] + (1.0 - self.decay) * v, p=2, dim=0
            )

    def forward(self, query: torch.Tensor, slot: int) -> torch.Tensor:
        if slot < 0 or slot >= self.num_slots:
            return torch.zeros(self.dim, device=query.device, dtype=query.dtype)
        base = self._state[slot].to(query.device, dtype=query.dtype)
        q = self.q_proj(query)
        k = self.k_proj(base)
        gate = torch.sigmoid((q * k).sum() / (self.dim ** 0.5))
        return gate * self.v_proj(base)

    def export_state(self):
        return {"state": [s.cpu().float() for s in self._state], "meta": list(self._meta)}

    def load_state(self, sd: dict):
        self._state = [s.cpu().float() for s in sd.get("state", [torch.zeros(self.dim) for _ in range(self.num_slots)])]
        self._meta = list(sd.get("meta", [{} for _ in range(self.num_slots)]))[:self.num_slots]
        self._meta += [{} for _ in range(self.num_slots-len(self._meta))]

    def reset_short(self):
        self._state = [torch.zeros(self.dim) for _ in range(self.num_slots)]
        self._meta = [{} for _ in range(self.num_slots)]


class PersistentVault(nn.Module):
    """② 长期固化记忆库：低动量软更新（高 decay 慢并入），高频相似自动合并，
    低频条目随容量老化淘汰；写入条目 detach，检索投影可微分。单条反例不直接推翻
    已沉淀结构，多维证据一致后才稳定；reset_all 清空，纳入 ckpt 导出/恢复。"""

    def __init__(self, dim: int, num_slots: int = 4, capacity: int = 64,
                 decay: float = 0.85, merge_sim: float = 0.9):
        super().__init__()
        self.dim = dim
        self.num_slots = num_slots
        self.capacity = capacity
        self.decay = decay
        self.merge_sim = merge_sim
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.temperature = nn.Parameter(torch.tensor(1.0))
        self._state = [torch.zeros(dim) for _ in range(num_slots)]
        self._hist = [[] for _ in range(num_slots)]
        self._hits = [[] for _ in range(num_slots)]  # 访问计数（老化用）
        self._meta = [[] for _ in range(num_slots)]

    def write(self, slot: int, vec: torch.Tensor, metadata=None):
        if slot < 0 or slot >= self.num_slots:
            return
        v = F.normalize(vec.detach().float().cpu(), p=2, dim=0)
        hist = self._hist[slot]
        merged = False
        if hist:
            sims = [float(F.cosine_similarity(v.unsqueeze(0), h.unsqueeze(0), dim=-1)) for h in hist]
            j = int(max(range(len(sims)), key=lambda i: sims[i]))
            if sims[j] >= self.merge_sim:
                # 高频相似：软合并进既有条目，不新增栈
                hist[j] = F.normalize(self.decay * hist[j] + (1.0 - self.decay) * v, p=2, dim=0)
                self._hits[slot][j] += 1
                if metadata: self._meta[slot][j].setdefault("evidence_ids", []).append(metadata.get("evidence_id"))
                merged = True
        if not merged:
            hist.append(v)
            self._hits[slot].append(1)
            self._meta[slot].append(dict(metadata or {}))
            if len(hist) > self.capacity:
                # 老化淘汰：优先挤出访问计数最低的最旧条目
                pop_idx = min(range(len(hist)), key=lambda i: (self._hits[slot][i], i))
                hist.pop(pop_idx)
                self._hits[slot].pop(pop_idx)
                self._meta[slot].pop(pop_idx)
        if self._state[slot].norm() < 1e-5:
            self._state[slot] = v.clone()
        else:
            self._state[slot] = F.normalize(
                self.decay * self._state[slot] + (1.0 - self.decay) * v, p=2, dim=0
            )

    def forward(self, query: torch.Tensor, slot: int):
        hist = self._hist[slot] if 0 <= slot < self.num_slots else []
        if not hist:
            base = self._state[slot] if 0 <= slot < self.num_slots else torch.zeros(self.dim)
            return base.to(query.device, dtype=query.dtype), 0.0
        q = self.q_proj(query)
        # 长期库条目常驻 CPU，检索时显式迁移到模型设备。
        hist_t = [h.to(device=query.device, dtype=query.dtype) for h in hist]
        k = torch.stack([self.k_proj(h.unsqueeze(0)).squeeze(0) for h in hist_t], dim=0)
        v = torch.stack([self.v_proj(h.unsqueeze(0)).squeeze(0) for h in hist_t], dim=0)
        sim = (k @ q) / (self.dim ** 0.5)
        w = torch.softmax(sim / self.temperature.clamp(min=0.1), dim=0)
        hit = float((w.max() > 0.3).float().item())  # 命中统计：最高权重超阈值
        return w @ v, hit

    def export_state(self):
        return {
            "state": [s.cpu().float() for s in self._state],
            "hist": [list(x) for x in self._hist],
            "hits": [list(x) for x in self._hits],
            "meta": [list(x) for x in self._meta],
        }

    def load_state(self, sd: dict):
        self._state = [
            s.cpu().float() for s in sd.get(
                "state", [torch.zeros(self.dim) for _ in range(self.num_slots)])
        ]
        self._hist = [list(x) for x in sd.get("hist", [[] for _ in range(self.num_slots)])]
        self._hits = [list(x) for x in sd.get("hits", [[] for _ in range(self.num_slots)])]
        self._meta = [list(x) for x in sd.get("meta", [[] for _ in range(self.num_slots)])]
        for i in range(self.num_slots):
            self._meta[i] = (self._meta[i] + [{} for _ in range(len(self._hist[i]))])[:len(self._hist[i])]

    def reset_all(self):
        self._state = [torch.zeros(self.dim) for _ in range(self.num_slots)]
        self._hist = [[] for _ in range(self.num_slots)]
        self._hits = [[] for _ in range(self.num_slots)]
        self._meta = [[] for _ in range(self.num_slots)]


class SourceGate(nn.Module):
    """C: 多源记忆可学习混合门。各源向量经独立打分头 → softmax 归一化权重 → 加权融合。
    检索条目仍 detach（端侧），门控打分头参数可回传梯度；阶段标量退为先验缩放。"""

    def __init__(self, dim: int, n_sources: int = 5):
        super().__init__()
        self.score = nn.ModuleList([nn.Linear(dim, 1) for _ in range(n_sources)])

    def forward(self, sources):
        if len(sources) != len(self.score):
            raise ValueError(f"SourceGate 需要 {len(self.score)} 个来源，实际收到 {len(sources)} 个")
        logits = torch.cat([s(v) for s, v in zip(self.score, sources)], dim=-1)
        w = torch.softmax(logits, dim=-1)              # 1, n
        vecs = torch.stack(sources, dim=0)             # n, dim
        fused = (w.unsqueeze(-1) * vecs).sum(0).squeeze(0)
        return fused, w.squeeze(0)


class GlobalSegmentCore(nn.Module):
    """全局聚合 + 段间扫描 + 门控回流的融合核心。
    输出全局语境向量，喂给 decoder 现有 FiLM 通道与 relay 条件。"""

    def __init__(self, dim: int, num_slots: int = 4, mem_capacity: int = 64,
                 ssm_slots: int = 2, vault_capacity: int = 64,
                 transient_decay: float = 0.5, vault_decay: float = 0.85,
                 vault_merge_sim: float = 0.9):
        super().__init__()
        self.dim = dim
        self.mem = SoftMemoryBank(dim, num_slots, mem_capacity)
        # ② 双层记忆：短时可微分状态 + 长期固化库
        self.transient = TransientState(dim, num_slots, decay=transient_decay)
        self.vault = PersistentVault(
            dim, num_slots, capacity=vault_capacity,
            decay=vault_decay, merge_sim=vault_merge_sim,
        )
        self.ssm = SegmentSSM(dim, slots=ssm_slots)
        self.fuse = nn.Linear(dim * 4, dim)
        self.fuse_gate = nn.Linear(dim * 2, dim)
        # ③ 源路由门：概念原型 / 细节片段 / 短时状态 / 长期库 / 全局段间流
        self.source_gate = SourceGate(dim, n_sources=5)
        self.last_vault_hit = 0.0

    def forward(self, cur_vec: torch.Tensor, slot: int, write: bool = False, metadata=None) -> torch.Tensor:
        mem_vec = self.mem(cur_vec, slot)
        transient_vec = self.transient(cur_vec, slot)
        vault_vec, self.last_vault_hit = self.vault(cur_vec, slot)
        ssm_vec = self.ssm(cur_vec, metadata=metadata)
        # 缓存短时/长期向量，供源路由门 fuse_sources 复用
        self.last_transient_vec = transient_vec
        self.last_vault_vec = vault_vec
        fused = self.fuse(torch.cat([mem_vec, transient_vec, vault_vec, ssm_vec], dim=-1))
        g = torch.sigmoid(self.fuse_gate(torch.cat([cur_vec, fused], dim=-1)))
        out = g * cur_vec + (1.0 - g) * fused
        if write:
            self.mem.write(slot, cur_vec, metadata=metadata)
            self.transient.write(slot, cur_vec, metadata=metadata)
            self.vault.write(slot, cur_vec, metadata=metadata)
        return F.normalize(out, p=2, dim=-1)

    def fuse_sources(self, pv: torch.Tensor, mv: torch.Tensor, dv: torch.Tensor,
                     pctx: torch.Tensor, global_vec: torch.Tensor,
                     mem_weight: float = 1.0):
        """③ 五源路由：概念(原型+近邻) / 细节上下文(细节+前文) /
        短时 transient / 长期 vault / 全局段间流。返回融合向量和五源权重。"""
        transient_vec = getattr(self, "last_transient_vec", None)
        vault_vec = getattr(self, "last_vault_vec", None)
        if transient_vec is None:
            transient_vec = torch.zeros_like(global_vec)
        if vault_vec is None:
            vault_vec = torch.zeros_like(global_vec)
        concept_vec = F.normalize(0.65 * pv + 0.35 * mv, p=2, dim=-1)
        detail_context_vec = F.normalize(0.70 * dv + 0.30 * pctx, p=2, dim=-1)
        fused, w = self.source_gate([
            concept_vec, detail_context_vec, transient_vec, vault_vec, global_vec
        ])
        fused = mem_weight * fused + (1.0 - mem_weight) * global_vec
        return F.normalize(fused, p=2, dim=-1), w

    def reset_short(self):
        self.ssm.reset()
        self.transient.reset_short()

    def reset_all(self):
        self.reset_short()
        self.mem.reset()
        self.vault.reset_all()

    def export_state(self):
        return {
            "mem": self.mem.export_state(),
            "transient": self.transient.export_state(),
            "vault": self.vault.export_state(),
            "ssm": self.ssm.export_state(),
        }

    def load_state(self, sd: dict):
        if "mem" in sd:
            self.mem.load_state(sd["mem"])
        if "transient" in sd:
            self.transient.load_state(sd["transient"])
        if "vault" in sd:
            self.vault.load_state(sd["vault"])
        if "ssm" in sd:
            self.ssm.load_state(sd["ssm"])


class SegmentRecurrence(nn.Module):
    """共享递归树 + 逐节点 ACT + 每样本计算预算。

    每个节点单独预测 halt_prob；已停止节点不再进入下一层 GRU，
    预算超限时按继续概率保留 top-k 活跃节点。树池化仍保留已停止节点的摘要，
    因而停止计算不等于删除历史信息。
    """
    def __init__(self, dim: int, segment_size: int = 32, tree_levels: int = 4,
                 max_depth: int = 6, l1_iters: int = 1, halt_threshold: float = 0.6,
                 compute_budget_nodes: int = 256):
        super().__init__()
        self.dim = dim
        self.segment_size = max(4, int(segment_size))
        self.max_depth = max(1, min(int(max_depth), 16))
        self.tree_levels = max(1, min(int(tree_levels), self.max_depth))
        self.l1_iters = max(1, int(l1_iters))
        self.halt_threshold = float(halt_threshold)
        self.compute_budget_nodes = max(1, int(compute_budget_nodes))
        self.recursive_gru = nn.GRU(dim, dim, num_layers=1, batch_first=True)
        self.pair_pool = nn.Sequential(nn.Linear(dim * 2, dim), nn.LayerNorm(dim), nn.GELU())
        self.stop_head = nn.Sequential(nn.Linear(dim, max(16, dim // 4)), nn.GELU(), nn.Linear(max(16, dim // 4), 1))
        self.upper_gate = nn.Linear(dim * 2, dim)
        self.upper_fuse = nn.Linear(dim * 2, dim)
        self.recon_head = nn.Linear(dim, dim)
        self.leaf_fuse = nn.Linear(dim * 2, dim)
        self.recur_gate = nn.Linear(dim * 2, dim)

    def _pair_pool(self, h):
        B, S, D = h.shape
        if S % 2:
            h = F.pad(h, (0, 0, 0, 1)); S += 1
        pairs = h.reshape(B, S // 2, 2, D)
        return self.pair_pool(torch.cat([pairs[:, :, 0], pairs[:, :, 1]], dim=-1))

    @staticmethod
    def _broadcast_nodes(nodes, target_count):
        rep = nodes.unsqueeze(2).expand(nodes.shape[0], nodes.shape[1], 2, nodes.shape[2])
        rep = rep.reshape(nodes.shape[0], -1, nodes.shape[-1])
        if rep.shape[1] < target_count:
            rep = F.pad(rep, (0, 0, 0, target_count - rep.shape[1]))
        return rep[:, :target_count]

    def _run_active(self, x, active):
        # 每个样本独立压缩活跃节点后执行 GRU；不把不同样本串成一条序列。
        rows = []
        for b in range(x.shape[0]):
            idx = active[b, :, 0].nonzero(as_tuple=False).flatten()
            base = x[b]
            if idx.numel() == 0:
                rows.append(base)
                continue
            seq = base.index_select(0, idx).unsqueeze(0)
            h, _ = self.recursive_gru(seq)
            updated = base.index_copy(0, idx, h.squeeze(0))
            rows.append(updated)
        return torch.stack(rows, dim=0)

    def _budget_mask(self, scores, active):
        out = active.clone()
        for b in range(scores.shape[0]):
            idx = active[b, :, 0].nonzero(as_tuple=False).flatten()
            if idx.numel() > self.compute_budget_nodes:
                vals = scores[b, idx, 0]
                keep_local = torch.topk(vals, k=self.compute_budget_nodes, largest=True).indices
                keep = idx.index_select(0, keep_local)
                mask = torch.zeros_like(out[b, :, 0]); mask[keep] = 1.0
                out[b, :, 0] = mask
        return out

    def forward(self, X: torch.Tensor, stop_gates=None):
        B, L, D = X.shape
        seg = self.segment_size
        pad = (seg - L % seg) % seg
        Xp = F.pad(X, (0, 0, 0, pad)) if pad else X
        S = Xp.shape[1] // seg
        leaves = Xp.reshape(B, S, seg, D).mean(dim=2)
        current = leaves
        leaf_context = leaves
        active = torch.ones((B, S, 1), device=X.device, dtype=X.dtype)
        depth_terms, halt_terms, consist_terms = [], [], []
        tree_nodes = [leaves]
        executed = 0
        budget_used = 0

        for level in range(self.tree_levels):
            if current.shape[1] <= 1 or executed >= self.max_depth or not bool((active > 0).any()):
                break
            active = self._budget_mask(1.0 - torch.sigmoid(self.stop_head(current.detach())), active)
            recurrent = self._run_active(current, active)
            halt_prob = torch.sigmoid(self.stop_head(recurrent))  # [B, nodes, 1]
            if self.training:
                cont = (1.0 - halt_prob).clamp(0.0, 1.0) * active
                next_active = active * (halt_prob.detach() < 0.98).to(X.dtype)
            else:
                keep = (halt_prob <= self.halt_threshold).to(X.dtype)
                cont = (1.0 - halt_prob) * keep * active
                next_active = keep * active
            next_active = self._budget_mask(1.0 - halt_prob.detach(), next_active)
            # 已停止节点保持原始表示，参与上层摘要但不再执行递归块。
            recurrent = active * recurrent + (1.0 - active) * current
            upper = self._pair_pool(recurrent)
            if next_active.shape[1] % 2:
                active_pad = F.pad(next_active, (0, 0, 0, 1))
            else:
                active_pad = next_active
            upper_active = active_pad.reshape(B, -1, 2, 1).amax(dim=2)
            upper = self._run_active(upper, upper_active)
            back = self._broadcast_nodes(upper, current.shape[1])
            route = torch.sigmoid(self.upper_gate(torch.cat([recurrent, back], dim=-1)))
            fused = torch.tanh(self.upper_fuse(torch.cat([recurrent, back], dim=-1)))
            current_mix = route * recurrent + (1.0 - route) * (recurrent + cont * fused)
            leaf_back = current_mix
            while leaf_back.shape[1] < leaf_context.shape[1]:
                leaf_back = self._broadcast_nodes(leaf_back, min(leaf_context.shape[1], leaf_back.shape[1] * 2))
            leaf_back = leaf_back[:, :leaf_context.shape[1]]
            recon = self.recon_head(leaf_back)
            consist_terms.append(F.mse_loss(recon, leaf_context.detach()))
            leaf_context = leaf_context + cont.mean(dim=1, keepdim=True) * (leaf_back - leaf_context)
            depth_terms.append(cont.mean())
            halt_terms.append((halt_prob * active).sum() / active.sum().clamp_min(1.0))
            budget_used += int(active.sum().detach().item())
            current = upper
            tree_nodes.append(current)
            active = upper_active
            executed += 1

        if current.shape[1] > 0:
            high = self._run_active(current, active)
            high_to_leaf = high
            while high_to_leaf.shape[1] < leaf_context.shape[1]:
                high_to_leaf = self._broadcast_nodes(high_to_leaf, min(leaf_context.shape[1], high_to_leaf.shape[1] * 2))
            high_to_leaf = high_to_leaf[:, :leaf_context.shape[1]]
            leaf_context = 0.5 * leaf_context + 0.5 * high_to_leaf
        seg_exp = leaf_context.unsqueeze(2).expand(B, leaf_context.shape[1], seg, D).reshape(B, -1, D)[:, :L]
        pair = torch.cat([X, seg_exp], dim=-1)
        fused = self.leaf_fuse(pair)
        gate = torch.sigmoid(self.recur_gate(pair))
        out = gate * X + (1.0 - gate) * fused
        if depth_terms:
            depth_penalty = torch.stack(depth_terms).mean()
            halt_rate = torch.stack(halt_terms).mean()
            mean_depth = 1.0 + torch.stack(depth_terms).sum()
            consist_loss = torch.stack(consist_terms).mean()
        else:
            depth_penalty = X.new_zeros(()); halt_rate = X.new_zeros(())
            mean_depth = X.new_tensor(1.0); consist_loss = X.new_zeros(())
        stats = {"mean_depth": float(mean_depth.detach().item()),
                 "halt_rate": float(halt_rate.detach().item()),
                 "depth_penalty": depth_penalty, "consist_loss": consist_loss,
                 "executed_levels": int(executed), "budget_nodes": int(budget_used),
                 "tree_nodes": tree_nodes}
        return out, stats


class StageEvolvingModel(PriorGuidedModel):
    def __init__(self, inner_model, char_prior, trans_bias, stage_ctrl: StageEvolutionController):
        super().__init__(inner_model, char_prior, trans_bias, max_steps=stage_ctrl.cycle_steps)
        self.stage_ctrl = stage_ctrl
        self.gscore = GlobalSegmentCore(
            self.cfg["dim"],
            num_slots=self.cfg.get("mem_slots", 4),
            mem_capacity=self.cfg.get("mem_capacity", 64),
            ssm_slots=self.cfg.get("ssm_slots", 2),
            vault_capacity=self.cfg.get("vault_capacity", 64),
            transient_decay=self.cfg.get("transient_decay", 0.5),
            vault_decay=self.cfg.get("vault_decay", 0.85),
            vault_merge_sim=self.cfg.get("vault_merge_sim", 0.9),
        )
        # G/①: 层级递归树聚合（外挂主干表征，回流调制，ACT 自适应停止）
        self.recur = SegmentRecurrence(
            self.cfg["dim"],
            segment_size=self.cfg.get("segment_size", 32),
            tree_levels=self.cfg.get("tree_levels", 2),
            max_depth=self.cfg.get("max_tree_depth", 3),
            l1_iters=self.cfg.get("seg_recur_iters", 2),
            halt_threshold=self.cfg.get("halt_threshold", 0.6),
            compute_budget_nodes=self.cfg.get("compute_budget_nodes", 256),
        )

    def prior_decay(self, step):
        return self.stage_ctrl.state(step)["prior_scale"]

    def encode_x(self, in_tok, in_pos, in_gram, in_role, in_lang):
        """编码器输出 + 层级递归树回流。返回 (X, recur_stats)，
        recur_stats 含 mean_depth/halt_rate/consist_loss 供观测与正则。"""
        X = self.encoder(in_tok, in_pos, in_gram, in_role, in_lang) - self.mean_embed
        out, stats = self.recur(X, stop_gates=None)
        return out, stats


class WordRelayHead(nn.Module):
    def __init__(self, vocab_size: int, dim: int):
        super().__init__()
        self.word_emb = nn.Embedding(vocab_size, dim)
        self.gru = nn.GRU(dim * 2, dim, batch_first=True)
        self.proj = nn.Linear(dim, vocab_size)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward_train(self, base_logits: torch.Tensor, target_tok: torch.Tensor, xiang_vec: torch.Tensor, scale: float = 0.5):
        B, T, _ = base_logits.shape
        prev_tok = torch.zeros_like(target_tok)
        prev_tok[:, 1:] = target_tok[:, :-1]
        w_emb = self.word_emb(prev_tok)
        x_exp = xiang_vec.unsqueeze(1).expand(B, T, -1)
        h_seq, _ = self.gru(torch.cat([w_emb, x_exp], dim=-1))
        return base_logits + scale * self.proj(h_seq)

    @torch.no_grad()
    def decode_with_rules(
        self,
        base_logits_1d: torch.Tensor,
        xiang_vec_1d: torch.Tensor,
        start_wid: int,
        max_steps: int,
        role_preds_1d: torch.Tensor,
        causal_graph: CausalStructureGraph,
        vocab,
        punct_ids: set,
        relay_scale: float = 0.5,
    ):
        id2char = {v: k for k, v in vocab.char2id.items()}
        T, V = base_logits_1d.shape
        steps_n = min(T, max_steps)
        h = torch.zeros(1, 1, xiang_vec_1d.shape[0], device=base_logits_1d.device)
        cur_wid = start_wid
        chosen_ids = []
        recent_chars = []
        punct_cooldown = 0
        repeat_fixes = 0
        punct_blocks = 0

        for t in range(steps_n):
            w_emb = self.word_emb(torch.tensor([[cur_wid]], device=base_logits_1d.device))
            inp = torch.cat([w_emb, xiang_vec_1d.view(1, 1, -1)], dim=-1)
            out_h, h = self.gru(inp, h)
            row = base_logits_1d[t] + relay_scale * self.proj(out_h[0, 0])

            prev_role = int(role_preds_1d[t - 1].item()) if t > 0 else 0
            row = row + causal_graph.transition_bonus(prev_role, V, base_logits_1d.device)

            if len(recent_chars) >= 1:
                lw = vocab.char2id.get(recent_chars[-1])
                if lw is not None and 0 <= lw < V:
                    row[lw] -= 3.0
            if len(recent_chars) >= 2:
                if recent_chars[-1] == recent_chars[-2]:
                    lw = vocab.char2id.get(recent_chars[-1])
                    if lw is not None and 0 <= lw < V:
                        row[lw] -= 4.5
                        repeat_fixes += 1
                lw2 = vocab.char2id.get(recent_chars[-2])
                if lw2 is not None and 0 <= lw2 < V:
                    row[lw2] -= 1.2

            disallow_punct = (
                t == 0
                or punct_cooldown > 0
                or (len(recent_chars) >= 1 and recent_chars[-1] in CAUSAL_CUES)
            )
            if disallow_punct:
                for pid in punct_ids:
                    if 0 <= pid < V:
                        row[pid] -= 8.0
                        punct_blocks += 1

            topk_vals, topk_ids = torch.topk(row, k=min(4, V))
            best_score = -1e9
            best_wid = int(topk_ids[0].item())
            for val, cid in zip(topk_vals.tolist(), topk_ids.tolist()):
                ch = id2char.get(cid, "")
                sc = float(val)
                if cid in punct_ids and disallow_punct:
                    sc -= 10.0
                if sc > best_score:
                    best_score = sc
                    best_wid = cid

            chosen_ids.append(best_wid)
            cur_wid = best_wid
            ch_chosen = id2char.get(best_wid, "")
            recent_chars.append(ch_chosen)
            if best_wid in punct_ids or ch_chosen in PUNCT_SET:
                punct_cooldown = 3
            elif punct_cooldown > 0:
                punct_cooldown -= 1

        return chosen_ids, {"repeat_fixes": repeat_fixes, "punct_guards": punct_blocks}


def compute_aux_losses(logits: torch.Tensor, target_tok: torch.Tensor, punct_ids: set, device):
    B, T, V = logits.shape
    colloc_loss = torch.tensor(0.0, device=device)
    if T > 1:
        nxt_target = target_tok[:, 1:]
        cur_logits = logits[:, :-1, :]
        valid = (nxt_target > 0).float()
        if valid.sum() > 0:
            ce_nxt = F.cross_entropy(cur_logits.reshape(-1, V), nxt_target.reshape(-1), reduction="none").view(B, T - 1)
            colloc_loss = (ce_nxt * valid).sum() / valid.sum().clamp(min=1.0)

    punct_loss = torch.tensor(0.0, device=device)
    if punct_ids:
        p_mask = torch.zeros(V, dtype=torch.bool, device=device)
        for pid in punct_ids:
            if 0 <= pid < V:
                p_mask[pid] = True
        if p_mask.any():
            probs = F.softmax(logits, dim=-1)
            p_prob = probs[:, :, p_mask].sum(dim=-1)
            adj_p = (p_prob[:, :-1] * p_prob[:, 1:]).mean() if T > 1 else torch.tensor(0.0, device=device)
            punct_loss = 0.4 * p_prob.mean() + 1.5 * adj_p

    return colloc_loss, punct_loss


# ==========================================
# 4. 主干训练、存档续训与抽检
# ==========================================
DEFAULT_CKPT = os.path.join(BASE_DIR, "xiang_v25_unified_ckpt.pt")


def lr_cosine_ratio(step: int, warmup: int, cycle: int, min_ratio: float) -> float:
    """A: 阶段感知学习率倍率。warmup 线性 0→1，之后按 cycle 周期 cosine 退火到 min_ratio。
    纯标量调度，不加参数；stage 倍率可经 stage_info 叠加（预留，默认 1.0）。"""
    warmup = max(1, int(warmup))
    if step < warmup:
        return (step + 1) / warmup
    prog = min(max((step - warmup) / max(cycle - warmup, 1), 0.0), 1.0)
    cos = 0.5 * (1.0 + math.cos(math.pi * prog))
    return min_ratio + (1.0 - min_ratio) * cos


def lr_adaptive_multiplier(loss_hist, gnorm_hist, window: int, lo: float, hi: float):
    """④ 梯度信噪比自适应倍率。
    - loss 下降快 → 适度抬升；loss 持平/上升 → 压低；
    - 梯度噪声（gnorm 相对波动）大 → 压低；
    倍率 clip 在 [lo, hi] 保护；窗口不足返回 1.0。返回 (multiplier, source)。"""
    if not loss_hist or len(loss_hist) < max(3, window // 2):
        return 1.0, "warmup"
    losses = list(loss_hist)
    gns = list(gnorm_hist) if gnorm_hist else [1.0]
    l0, l1 = losses[0], losses[-1]
    lmean = sum(losses) / len(losses) + 1e-8
    slope = (l1 - l0) / (len(losses) - 1) / lmean          # 归一化 loss 斜率/步
    drop = max(0.0, -slope)                                # 下降幅度
    reward = 0.6 * min(drop / 0.05, 1.0)
    gmean = sum(gns) / len(gns) + 1e-8
    gstd = (sum((g - gmean) ** 2 for g in gns) / len(gns)) ** 0.5
    noise = min(gstd / gmean, 1.0)
    penalty = 0.4 * noise
    adapt = 1.0 + reward - penalty
    adapt = min(max(adapt, lo), hi)
    return adapt, ("adapt" if abs(adapt - 1.0) > 1e-3 else "cosine")


def build_xiang_vec(x_seq, lang_val, valid_len, ctree, dbank, prev_ctx, mem_weight, vocab_size, device):
    cid = ctree.route_cid(lang_val, max(valid_len, 1))
    pv, mv, node_name, _ = ctree.retrieve(x_seq, lang_val, valid_len, device)
    dv, dbias = dbank.retrieve_detail(cid, x_seq, valid_len, vocab_size, device)
    pctx = prev_ctx.get(device)
    x_vec = 0.35 * pv + 0.25 * mv + 0.25 * dv + 0.15 * pctx
    sources = {"pv": pv, "mv": mv, "dv": dv, "pctx": pctx}
    return mem_weight * x_vec, dbias, node_name, sources


def run_eval(model, relay, ctree, dbank, prev_ctx, causal_graph, vocab, cfg, punct_ids, holdout_pairs, step_num):
    if not holdout_pairs:
        return
    model.eval()
    relay.eval()
    prev_ctx.reset()
    # ⑤ 独立评测状态隔离：清短时/长期残留，每条样本再清短时，防跨样本污染指标
    model.gscore.reset_all()
    print(f"\n-- [step={step_num}] 主干抽检（前 4 条） --")
    for q, exp_a in holdout_pairs[:4]:
        model.gscore.reset_short()
        ids, pos, gram, role = text_to_three_tags(q)
        if not ids:
            continue
        g2, r2 = remap_tags_keep_pad_zero(gram, role)
        tok_ids = vocab.encode(ids)
        lang_val = detect_language(q)
        lang_list = [lang_val] * len(ids)
        tok_ids, pos, g2, r2, lang_list = pad_to_block(
            [tok_ids, pos, g2, r2, lang_list], [0, 0, 0, 0, 0], max_len=cfg["seq_max"]
        )
        with torch.no_grad():
            tin = torch.tensor([tok_ids], dtype=torch.long, device=DEVICE)
            tpos = torch.tensor([pos], dtype=torch.long, device=DEVICE)
            tgram = torch.tensor([g2], dtype=torch.long, device=DEVICE)
            trole = torch.tensor([r2], dtype=torch.long, device=DEVICE)
            tlang = torch.tensor([lang_list], dtype=torch.long, device=DEVICE)

            X, _ = model.encode_x(tin, tpos, tgram, trole, tlang)
            X_levels, _ = model.hier(X)
            _, Y_quant, _, _ = model.transition(X, 0.15, valid_mask=(tin != 0))

            vl = len(ids)
            slot = ctree.route_cid(lang_val, vl)
            cur_vec = X[0, :vl].mean(dim=0)
            global_vec = model.gscore(cur_vec, slot, write=False)
            with torch.no_grad():
                _, d_bias, node_name, sources = build_xiang_vec(
                    X[0], lang_val, vl, ctree, dbank, prev_ctx, 1.0, cfg["vocab_size"], DEVICE
                )
            x_vec, _ = model.gscore.fuse_sources(
                sources["pv"], sources["mv"], sources["dv"], sources["pctx"],
                global_vec, mem_weight=1.0,
            )
            out = model.decoder(Y_quant, X_levels, crystal_vec=x_vec.unsqueeze(0))
            guided_logits, _ = model._apply_prior_to_logits(
                out["word_logits"] + 0.20 * d_bias.unsqueeze(0).unsqueeze(0), tin, step=step_num
            )
            role_preds_1d = out["role_logits"].argmax(dim=-1)[0]
            start_wid = int(tin[0, max(len(ids) - 1, 0)].item())

            gen_ids, rep = relay.decode_with_rules(
                base_logits_1d=guided_logits[0],
                xiang_vec_1d=x_vec,
                start_wid=start_wid,
                max_steps=len(ids) + 14,
                role_preds_1d=role_preds_1d,
                causal_graph=causal_graph,
                vocab=vocab,
                punct_ids=punct_ids,
            )
            prev_ctx.update(X, torch.tensor([len(ids)], device=DEVICE))

        print(f"[in ] ({node_name}) {q}")
        print(f"[exp] {exp_a[:30]}")
        print(f"[got] {vocab.decode(gen_ids)[:30]} | {rep}")
    model.train()
    relay.train()


# ============================================================
# === 来源模块: run_diversity_v3_complete.py
# ============================================================
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_diversity_v3_complete.py —— V3 混合架构安全微调/评估/探针 + AR-GRU 对照单文件完整版
"""
import argparse
import copy
import json
import math
import os
import random
import shutil
import sys
import time
from collections import Counter

import torch
import torch.nn as nn
import torch.nn.functional as F

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

# =========================================================
# 1. Relay 训练前向（首 token 对齐 + 形状/空序列保护）与 Decoder 包装
# =========================================================
def relay_forward_train_guarded(
    relay: nn.Module,
    base_logits: torch.Tensor,
    target_tok: torch.Tensor,
    xiang_vec: torch.Tensor,
    scale: float = 0.75,
    start_tok: torch.Tensor | None = None,
    pad_id: int = 0,
) -> torch.Tensor:
    B, T, _ = base_logits.shape
    if T == 0:
        return base_logits

    if target_tok.shape != (B, T):
        raise ValueError(f"target_tok shape {target_tok.shape}, expected {(B, T)}")
    if start_tok is not None and start_tok.shape != (B,):
        raise ValueError(f"start_tok shape {start_tok.shape}, expected {(B,)}")
    if xiang_vec.shape[0] != B:
        raise ValueError(f"xiang_vec batch {xiang_vec.shape[0]} != {B}")

    prev_tok = torch.full_like(target_tok, int(pad_id))
    if start_tok is not None:
        prev_tok[:, 0] = start_tok.to(device=target_tok.device, dtype=target_tok.dtype)
    if T > 1:
        prev_tok[:, 1:] = target_tok[:, :-1]

    w_emb = relay.word_emb(prev_tok)
    x_exp = xiang_vec.unsqueeze(1).expand(B, T, -1)
    h_seq, _ = relay.gru(torch.cat([w_emb, x_exp], dim=-1))
    return base_logits + scale * relay.proj(h_seq)


class _V3DecGuarded(nn.Module):
    """统一的 V3 解码适配器：无论是否启用 AR relay，都把象数理上下文注入主解码器。

    relay=None 时严格走非自回归路径；relay 不参与前向、不引入自回归依赖。
    """
    def __init__(self, dec, cvec, db, rel, tgt_tok, src_tok, pad_id: int, st_holder: dict):
        super().__init__()
        self.dec = dec
        self.cvec = cvec
        self.db = db
        self.rel = rel
        self.tgt_tok = tgt_tok
        self.src_tok = src_tok
        self.pad_id = int(pad_id)
        self.st_holder = st_holder

    def forward(self, yq, xl, crystal_vec=None, gen_mask=None):
        if crystal_vec is None:
            merged = self.cvec
        else:
            merged = F.normalize(0.75 * self.cvec + 0.25 * crystal_vec, p=2, dim=-1)
        out_d = self.dec(yq, xl, crystal_vec=merged, gen_mask=gen_mask)
        logits = out_d["word_logits"] + 0.20 * self.db.unsqueeze(0).unsqueeze(0)

        if self.rel is not None:
            B, T, _ = logits.shape
            if T > 0:
                input_lens = (self.src_tok != self.pad_id).sum(dim=1).clamp(min=1)
                start_tok = self.src_tok.gather(1, (input_lens - 1).unsqueeze(1)).squeeze(1)
                logits = relay_forward_train_guarded(
                    relay=self.rel, base_logits=logits, target_tok=self.tgt_tok,
                    xiang_vec=merged, scale=0.75, start_tok=start_tok, pad_id=self.pad_id,
                )
        out_d["word_logits"] = logits
        self.st_holder["logits"] = logits
        self.st_holder["role_logits"] = out_d.get("role_logits")
        return out_d


# =========================================================
# 2. 词表兼容、数据加载、指标评估与多样性统计
# =========================================================
def _build_corpus_texts(train_pairs: list) -> list:
    """建表文本 = 训练对 q/a ∪ 内置意图种子句（统一口径，避免历史入口漏并导致词表漂移）。"""
    texts = [t for q, a in train_pairs for t in (q, a)]
    texts.extend(INTENT_SEED_TEXTS)
    return texts


def build_vocab_with_ckpt_check(train_pairs: list, st: dict):
    saved_c2i = st.get("vocab_char2id") if isinstance(st, dict) else None
    if isinstance(saved_c2i, dict) and saved_c2i:
        try:
            mapping = {str(k): int(v) for k, v in saved_c2i.items()}
            ids = sorted(mapping.values())
            vocab_size = int(st.get("vocab_size", max(ids + [3]) + 1))
            valid = (
                len(set(ids)) == len(ids)
                and ids == list(range(4, 4 + len(ids)))
                and max(ids, default=3) < vocab_size
            )
            if not valid:
                raise ValueError("词表 ID 非连续、重复、越界或保留位冲突")
            model_sd = st.get("model", {})
            word_w = model_sd.get("inner.decoder.word_head.weight")
            if word_w is None or int(word_w.shape[0]) != vocab_size:
                raise ValueError("词表大小与检查点 decoder.word_head 权重行数不一致")
            vocab = CharVocab(_build_corpus_texts(train_pairs))
            vocab.char2id = mapping
            vocab.id2char = {v: k for k, v in mapping.items()}
            vocab.vocab_size = vocab_size
            print(f"[vocab-check] 已恢复检查点词表映射 (vocab_size={vocab.vocab_size}, chars={len(mapping)})")
            return vocab, True
        except Exception as exc:
            print(f"[vocab-check] 检查点词表映射无效：{exc}")

    vocab = CharVocab(_build_corpus_texts(train_pairs))
    print(
        f"[vocab-check] 检查点未提供可验证的 vocab_char2id；"
        f"当前词表={vocab.vocab_size}。拒绝仅凭 embedding 行数猜测字符 ID。"
    )
    return vocab, False



def text_to_tensors_v3(text: str, vocab, cfg: dict, device):
    max_l = int(cfg.get("seq_max", 16))
    unk_id = int(getattr(vocab, "unk", 1))
    pad_id = int(getattr(vocab, "pad", 0))

    # 取真实 POS/GRAM/ROLE 标签（探针通道不能用 arange 占位，否则 pos_tag_emb 越界）
    ids, pos, gram, role = text_to_three_tags(text)
    if not ids:
        ids = list(text.strip()) or ["空"]
        pos = [POS_DEF["x"]] * len(ids)
        gram = [GRAM_DEF["NONE"]] * len(ids)
        role = [ROLE_DEF["NONE"]] * len(ids)
    g2, r2 = remap_tags_keep_pad_zero(gram, role)
    lang_val = detect_language(text)

    ids = ids[:max_l]; pos = pos[:max_l]; g2 = g2[:max_l]; r2 = r2[:max_l]
    tok_ids = [vocab.char2id.get(ch, unk_id) for ch in ids]
    lang_list = [lang_val] * len(tok_ids)
    valid_len = max(len(tok_ids), 1)

    pad_len = max(max_l - len(tok_ids), 0)
    tok_list = tok_ids + [pad_id] * pad_len
    pos_list = pos + [0] * pad_len
    gram_list = g2 + [0] * pad_len
    role_list = r2 + [0] * pad_len
    lang_list = lang_list + [0] * pad_len

    tin = torch.tensor([tok_list], dtype=torch.long, device=device)
    tpos = torch.tensor([pos_list], dtype=torch.long, device=device)
    tgram = torch.tensor([gram_list], dtype=torch.long, device=device)
    trole = torch.tensor([role_list], dtype=torch.long, device=device)
    tlang = torch.tensor([lang_list], dtype=torch.long, device=device)
    tvl = torch.tensor([valid_len], dtype=torch.long, device=device)
    return tin, tpos, tgram, trole, tlang, tvl


def compute_unk_ratio(pairs, vocab) -> float:
    unk_id = int(getattr(vocab, "unk", 1))
    pad_id = int(getattr(vocab, "pad", 0))
    total = 0
    unk_cnt = 0
    for q, a in pairs:
        for txt in (q, a):
            for ch in txt:
                cid = vocab.char2id.get(ch, unk_id)
                if cid != pad_id:
                    total += 1
                    if cid == unk_id:
                        unk_cnt += 1
    return round(unk_cnt / max(total, 1) * 100, 2)


def make_loader(pairs, vocab, cfg, shuffle: bool):
    if not pairs:
        return None
    ds = CausalDataset(pairs, vocab)
    ds.samples = [
        (map_sample_tags(q_s), map_sample_tags(a_s))
        for q_s, a_s in ds.samples
    ]

    def safe_collate(batch):
        tensors = collate_pad(batch)
        max_l = int(cfg["seq_max"])
        return tuple(t[:, :max_l] if t.dim() >= 2 and t.shape[1] > max_l else t for t in tensors)

    return torch.utils.data.DataLoader(
        ds, batch_size=int(cfg["batch_size"]), shuffle=shuffle,
        drop_last=False, collate_fn=safe_collate,
    )


def eval_layers_v3(model, loader, vocab, global_step: int, max_batches: int = 15):
    """主干基线评测（不含外部记忆/上下文路由）；不可冒充完整部署链路评测。"""
    if loader is None:
        return None
    model.eval()
    pad_id = int(getattr(vocab, "pad", 0))
    unk_id = int(getattr(vocab, "unk", 1))
    high_freq_ids = {
        wid for ch, wid in vocab.char2id.items()
        if ch in {"的", "了", "地", "得", "一", "个", "上", "来", "去", "人"}
    }

    char_top1_ok = known_top1_ok = known_total = char_top5_ok = char_total = 0
    unk_target_cnt = hf_pred_cnt = hf_total_pred = bigram_hit = bigram_total = role_ok = role_total = 0

    with torch.no_grad():
        for b_idx, batch in enumerate(loader):
            if b_idx >= max_batches:
                break
            (in_tok, in_pos, in_gram, in_role, in_lang,
             out_tok, out_pos, out_gram, out_role, out_lang) = [b.to(DEVICE) for b in batch]

            _, _, info = model(
                in_tok, in_pos, in_gram, in_role, in_lang,
                out_tok, out_pos, out_gram, out_role,
                beta=0.15, crystal=None, step=max(global_step, 1),
            )
            X = info["X"]
            X_levels, _ = model.hier(X)
            _, Y_quant, _, _ = model.transition(X, 0.15, valid_mask=(in_tok != pad_id))
            out_d = model.decoder(Y_quant, X_levels, crystal_vec=None)

            logits = out_d["word_logits"]
            role_logits = out_d["role_logits"]
            mask = (out_tok != pad_id)
            known_mask = mask & (out_tok != unk_id)

            top1 = logits.argmax(dim=-1)
            top5 = logits.topk(k=min(5, logits.shape[-1]), dim=-1).indices

            char_top1_ok += ((top1 == out_tok) & mask).sum().item()
            known_top1_ok += ((top1 == out_tok) & known_mask).sum().item()
            known_total += known_mask.sum().item()
            char_top5_ok += ((top5 == out_tok.unsqueeze(-1)).any(dim=-1) & mask).sum().item()
            char_total += mask.sum().item()
            unk_target_cnt += ((out_tok == unk_id) & mask).sum().item()

            pred_valid = top1[mask]
            hf_total_pred += pred_valid.numel()
            if high_freq_ids:
                hf_mask = torch.zeros_like(pred_valid, dtype=torch.bool)
                for hfid in high_freq_ids:
                    if 0 <= hfid < logits.shape[-1]:
                        hf_mask |= (pred_valid == hfid)
                hf_pred_cnt += hf_mask.sum().item()

            B, T_len = out_tok.shape
            for b in range(B):
                for t in range(T_len - 1):
                    if mask[b, t] and mask[b, t + 1]:
                        bigram_total += 1
                        if top1[b, t] == out_tok[b, t] and top1[b, t + 1] == out_tok[b, t + 1]:
                            bigram_hit += 1

            r_mask = (out_role > 0) & mask
            r_pred = role_logits.argmax(dim=-1)
            role_ok += ((r_pred == out_role) & r_mask).sum().item()
            role_total += r_mask.sum().item()

    return {
        "char_top1": round(char_top1_ok / max(char_total, 1) * 100, 2),
        "known_char_top1": round(known_top1_ok / max(known_total, 1) * 100, 2),
        "char_top5": round(char_top5_ok / max(char_total, 1) * 100, 2),
        "hf_pred_ratio": round(hf_pred_cnt / max(hf_total_pred, 1) * 100, 2),
        "bigram_acc": round(bigram_hit / max(bigram_total, 1) * 100, 2),
        "role_acc": round(role_ok / max(role_total, 1) * 100, 2),
        "unk_pct": round(unk_target_cnt / max(char_total, 1) * 100, 2),
    }


def evaluate_by_language(model, pairs, vocab, cfg, step_num, max_batches=10):
    """按中文现代/文言/英文/日文分别报告；需要独立 holdout 才有解释价值。"""
    if not pairs: return {}
    names={0:"zh_modern",1:"zh_classical",2:"en",3:"ja"}
    grouped={i:[] for i in names}
    for q,a in pairs: grouped[detect_language(q)].append((q,a))
    result={}
    for lid,rows in grouped.items():
        if not rows: continue
        loader=make_loader(rows,vocab,cfg,shuffle=False)
        result[names[lid]]=eval_layers_v3(model,loader,vocab,step_num,max_batches=max_batches)
    return result


@torch.no_grad()
def calibrate_temperature(model, loader, max_batches=20):
    """仅用独立验证集拟合标量温度；无验证集返回 1.0，不宣称已校准。"""
    if loader is None: return {"temperature": 1.0, "ece": None, "nll": None, "samples": 0}
    model.eval(); logits_rows=[]; target_rows=[]
    for i,batch in enumerate(loader):
        if i>=max_batches: break
        (it,ip,ig,ir,il,ot,op,og,orr,ol)=[x.to(DEVICE) for x in batch]
        _,_,info=model(it,ip,ig,ir,il,ot,op,og,orr,beta=0.15,crystal=None,step=1)
        X=info["X"]; levels,_=model.hier(X); _,Y,_,_=model.transition(X,0.15,valid_mask=(it!=0))
        lg=model.decoder(Y,levels,crystal_vec=None)["word_logits"]
        mask=ot!=0
        if mask.any():
            logits_rows.append(lg[mask].detach().float().cpu()); target_rows.append(ot[mask].detach().cpu())
    if not logits_rows: return {"temperature":1.0,"ece":None,"nll":None,"samples":0}
    L=torch.cat(logits_rows)[:100000]; Y=torch.cat(target_rows)[:100000]
    temps=torch.linspace(0.5,3.0,51)
    nlls=[]
    for t in temps:
        nlls.append(float(F.cross_entropy(L/t,Y).item()))
    best_i=min(range(len(nlls)),key=nlls.__getitem__); temp=float(temps[best_i])
    probs=torch.softmax(L/temp,dim=-1); conf,pred=probs.max(dim=-1); correct=(pred==Y).float()
    ece=0.0
    for lo in torch.linspace(0,0.9,10):
        hi=lo+0.1; m=(conf>=lo)&(conf<(hi if hi<1 else 1.00001))
        if m.any(): ece += float(m.float().mean())*abs(float(conf[m].mean()-correct[m].mean()))
    return {"temperature":temp,"ece":round(ece,6),"nll":round(nlls[best_i],6),"samples":int(Y.numel())}


def compute_diversity_v3(texts: list):
    all_bg = []
    per_bg_sets = []
    adj_rep = 0
    total_chars = 0

    for s in texts:
        segments = []
        cur_seg = []
        for ch in s:
            if ch in PUNCT_SET or ch.isspace():
                if cur_seg:
                    segments.append(cur_seg)
                    cur_seg = []
            else:
                cur_seg.append(ch)
        if cur_seg:
            segments.append(cur_seg)

        s_bgs = []
        for seg in segments:
            total_chars += len(seg)
            for i in range(1, len(seg)):
                if seg[i] == seg[i - 1]:
                    adj_rep += 1
            for i in range(len(seg) - 1):
                bg = seg[i] + seg[i + 1]
                all_bg.append(bg)
                s_bgs.append(bg)
        per_bg_sets.append(set(s_bgs))

    distinct_2 = len(set(all_bg)) / max(len(all_bg), 1)
    pair_overlaps = []
    for i in range(len(per_bg_sets)):
        for j in range(i + 1, len(per_bg_sets)):
            u = per_bg_sets[i] | per_bg_sets[j]
            ov = (len(per_bg_sets[i] & per_bg_sets[j]) / len(u)) if u else 0.0
            pair_overlaps.append(ov)
    self_bg_overlap = sum(pair_overlaps) / max(len(pair_overlaps), 1)
    adj_char_rep = adj_rep / max(total_chars, 1)
    return {
        "distinct_2": round(distinct_2 * 100, 2),
        "self_bg_overlap": round(self_bg_overlap * 100, 2),
        "adj_char_rep": round(adj_char_rep * 100, 2),
    }


def decode_phrase_v3(
    relay, base_logits_1d, xiang_vec_1d, start_wid, max_steps,
    role_preds_1d, causal_graph, vocab, punct_ids,
):
    id2char = {v: k for k, v in vocab.char2id.items()}
    stop_punct_ids = {wid for ch, wid in vocab.char2id.items() if ch in {"。", "！", "？", "；", "："}}
    high_freq_chars = {"的", "了", "地", "得", "一", "个", "上", "来", "去", "人"}
    high_freq_ids = {wid for ch, wid in vocab.char2id.items() if ch in high_freq_chars}

    T, V = base_logits_1d.shape
    steps_n = min(T, max_steps)
    h = torch.zeros(1, 1, xiang_vec_1d.shape[0], device=base_logits_1d.device)
    cur_wid = start_wid
    chosen_ids, recent_chars, seen_bigrams, seen_trigrams = [], [], {}, {}
    punct_cooldown = 2
    repeat_fixes = punct_guards = 0

    for t in range(steps_n):
        w_emb = relay.word_emb(torch.tensor([[cur_wid]], device=base_logits_1d.device))
        inp = torch.cat([w_emb, xiang_vec_1d.view(1, 1, -1)], dim=-1)
        out_h, h = relay.gru(inp, h)
        row = (base_logits_1d[t] + 0.60 * relay.proj(out_h[0, 0])).clone()

        prev_role = int(role_preds_1d[t - 1].item()) if t > 0 else 0
        row = row + causal_graph.transition_bonus(prev_role, V, base_logits_1d.device)

        for hfid in high_freq_ids:
            if 0 <= hfid < V:
                ch_name = id2char.get(hfid, "")
                cnt_recent = sum(1 for c in recent_chars[-5:] if c == ch_name)
                row[hfid] -= 1.25 + 1.05 * cnt_recent

        if recent_chars:
            last_ch = recent_chars[-1]
            lw = vocab.char2id.get(last_ch)
            if lw is not None and 0 <= lw < V:
                row[lw] -= 4.5

            prev_ch = recent_chars[-2] if len(recent_chars) >= 2 else ""
            for cand_wid in range(min(V, len(id2char))):
                cand_ch = id2char.get(cand_wid, "")
                if not cand_ch or cand_ch in PUNCT_SET:
                    continue
                bg = last_ch + cand_ch
                if bg in seen_bigrams:
                    row[cand_wid] -= 3.5 * seen_bigrams[bg]
                if prev_ch:
                    tg = prev_ch + last_ch + cand_ch
                    if tg in seen_trigrams:
                        row[cand_wid] -= 5.0 * seen_trigrams[tg]

        must_block_punct = (t < 3) or (punct_cooldown > 0)
        if must_block_punct:
            for pid in punct_ids:
                if 0 <= pid < V:
                    row[pid] -= 14.0
                    punct_guards += 1

        if t < max(steps_n - 2, 1):
            for sp_id in stop_punct_ids:
                if 0 <= sp_id < V:
                    row[sp_id] -= 9.0

        topk_vals, topk_ids = torch.topk(row, k=min(12, V))
        best_score = -1e12
        best_wid = int(topk_ids[0].item())
        for val, cid in zip(topk_vals.tolist(), topk_ids.tolist()):
            sc = float(val)
            c_ch = id2char.get(cid, "")
            if must_block_punct and (cid in punct_ids or c_ch in PUNCT_SET):
                sc -= 25.0
            if recent_chars and c_ch == recent_chars[-1]:
                sc -= 8.0
            if recent_chars and c_ch and c_ch not in PUNCT_SET:
                bg_c = recent_chars[-1] + c_ch
                if bg_c in seen_bigrams:
                    sc -= 4.0 * seen_bigrams[bg_c]
            if sc > best_score:
                best_score = sc
                best_wid = cid

        chosen_ch = id2char.get(best_wid, "")
        hit_repeat = False
        if recent_chars and chosen_ch == recent_chars[-1]:
            hit_repeat = True
        if recent_chars and chosen_ch and chosen_ch not in PUNCT_SET:
            bg_now = recent_chars[-1] + chosen_ch
            if bg_now in seen_bigrams:
                hit_repeat = True
            seen_bigrams[bg_now] = seen_bigrams.get(bg_now, 0) + 1
            if len(recent_chars) >= 2 and recent_chars[-2] not in PUNCT_SET:
                tg_now = recent_chars[-2] + recent_chars[-1] + chosen_ch
                if tg_now in seen_trigrams:
                    hit_repeat = True
                seen_trigrams[tg_now] = seen_trigrams.get(tg_now, 0) + 1

        if hit_repeat:
            repeat_fixes += 1

        chosen_ids.append(best_wid)
        cur_wid = best_wid
        recent_chars.append(chosen_ch)

        if best_wid in punct_ids or chosen_ch in PUNCT_SET:
            punct_cooldown = 4
        elif punct_cooldown > 0:
            punct_cooldown -= 1

    return chosen_ids, {"repeat_fixes": repeat_fixes, "punct_guards": punct_guards}



@torch.no_grad()
def decode_non_ar_v3(base_logits_1d, vocab, max_steps, punct_ids, *, min_steps=4,
                     refine_rounds=3, confidence_threshold=0.18, length_ratio=1.35):
    """非自回归并行解码：多轮位置级细化，不把前一轮 token 回灌为下一位置输入。

    长度由输入长度比例与 logits 位置上限共同约束；停止由终止标点/低置信度决定。
    返回位置熵和平均置信度，作为校准监测值（不是已校准概率保证）。
    """
    id2char = {v: k for k, v in vocab.char2id.items()}
    avail = int(base_logits_1d.shape[0])
    target_len = min(avail, int(max_steps), max(int(min_steps), int(round(max_steps * length_ratio))))
    if target_len <= 0:
        return [], {"length": 0, "mean_confidence": 0.0, "mean_entropy": 0.0, "stop_reason": "empty"}
    logits = base_logits_1d[:target_len].float().clone()
    # Refinement 是并行 logits 校正：每轮只利用同轮分布的邻接一致性，不做自回归 token 输入。
    for _ in range(max(1, int(refine_rounds))):
        probs = torch.softmax(logits, dim=-1)
        top = probs.argmax(dim=-1)
        conf = probs.max(dim=-1).values
        smooth = logits.clone()
        if target_len > 1:
            left = F.one_hot(top[:-1], num_classes=logits.shape[-1]).to(logits.dtype)
            right = F.one_hot(top[1:], num_classes=logits.shape[-1]).to(logits.dtype)
            smooth[1:] += 0.025 * left
            smooth[:-1] += 0.025 * right
        # 低置信位置保留原始 logits 权重更高，避免错误邻位传播。
        mix = (0.15 * conf).unsqueeze(-1)
        logits = logits * (1.0 - mix) + smooth * mix
    probs = torch.softmax(logits, dim=-1)
    confs, ids = probs.max(dim=-1)
    entropy = -(probs.clamp_min(1e-9) * probs.clamp_min(1e-9).log()).sum(dim=-1)
    chosen = ids.tolist()
    # 最小重复与标点约束，不将选择结果回灌网络。
    recent = []
    for i, wid in enumerate(chosen):
        ch = id2char.get(int(wid), "")
        if i < 2 and (int(wid) in punct_ids or ch in PUNCT_SET):
            row = logits[i].clone()
            for pid in punct_ids:
                if 0 <= pid < row.numel(): row[pid] -= 8.0
            chosen[i] = int(row.argmax().item()); ch = id2char.get(chosen[i], "")
        if recent and ch and ch == recent[-1]:
            row = logits[i].clone(); row[int(wid)] -= 4.0
            chosen[i] = int(row.argmax().item()); ch = id2char.get(chosen[i], "")
        recent.append(ch)
    stop_ids = {wid for wid in punct_ids if id2char.get(wid, "") in "。！？.!?"}
    stop_at = None
    for i, wid in enumerate(chosen):
        if i + 1 >= min_steps and (wid in stop_ids or float(confs[i]) < confidence_threshold):
            stop_at = i + 1; break
    if stop_at is not None:
        chosen = chosen[:stop_at]
        stop_reason = "terminal_or_low_confidence"
    else:
        stop_reason = "length_budget"
    return chosen, {"length": len(chosen), "target_length": target_len,
                    "refine_rounds": max(1, int(refine_rounds)),
                    "mean_confidence": float(confs[:len(chosen)].mean().item()) if chosen else 0.0,
                    "mean_entropy": float(entropy[:len(chosen)].mean().item()) if chosen else 0.0,
                    "stop_reason": stop_reason}


def build_input_aware_xiang(X_one: torch.Tensor, vl: int, raw_x_vec: torch.Tensor, cur_weight: float = 0.65) -> torch.Tensor:
    eff_len = max(min(int(vl), X_one.shape[0]), 1)
    cur_feat = X_one[:eff_len].mean(dim=0)
    cur_norm = F.normalize(cur_feat, p=2, dim=-1)
    ctx_norm = F.normalize(raw_x_vec, p=2, dim=-1)
    merged = cur_weight * cur_norm + (1.0 - cur_weight) * ctx_norm
    scale = raw_x_vec.norm().item()
    return F.normalize(merged, p=2, dim=-1) * max(scale, 1e-4)


def run_probes_mode(
    model, relay, vocab, cfg, ctree, dbank, prev_ctx, causal_graph,
    punct_ids, samples_eval, global_step, cur_weight: float, reset_each: bool,
    use_relay: bool = False,
):
    model.eval()
    relay.eval()
    prev_ctx.reset()
    model.gscore.reset_all()
    rows, x_vecs, prob_vecs, gen_texts = [], [], [], []

    with torch.no_grad():
        for q, exp_a in samples_eval:
            if reset_each:
                prev_ctx.reset()
                model.gscore.reset_short()
            tin, tpos, tgram, trole, tlang, tvl = text_to_tensors_v3(q, vocab, cfg, DEVICE)
            vl = int(tvl[0].item())
            lang_val = int(tlang[0, 0].item())
            X, _ = model.encode_x(tin, tpos, tgram, trole, tlang)
            X_levels, _ = model.hier(X)
            _, Y_quant, _, _ = model.transition(X, 0.15, valid_mask=(tin != 0))

            slot = ctree.route_cid(lang_val, vl)
            cur_vec = X[0, :vl].mean(dim=0)
            global_vec = model.gscore(cur_vec, slot, write=False)
            with torch.no_grad():
                _, d_bias, node_name, sources = build_xiang_vec(
                    X[0], lang_val, vl, ctree, dbank, prev_ctx, 1.0, cfg["vocab_size"], DEVICE
                )
            fused, _ = model.gscore.fuse_sources(
                sources["pv"], sources["mv"], sources["dv"], sources["pctx"],
                global_vec, mem_weight=1.0,
            )
            x_vec = build_input_aware_xiang(X[0], vl, fused, cur_weight=cur_weight)

            out = model.decoder(Y_quant, X_levels, crystal_vec=x_vec.unsqueeze(0))
            guided_logits, _ = model._apply_prior_to_logits(
                out["word_logits"] + 0.20 * d_bias.unsqueeze(0).unsqueeze(0), tin, step=max(global_step, 1)
            )
            role_preds_1d = out["role_logits"].argmax(dim=-1)[0]
            start_wid = int(tin[0, max(vl - 1, 0)].item())
            if use_relay:
                gen_ids, rep = decode_phrase_v3(
                    relay=relay,
                    base_logits_1d=guided_logits[0],
                    xiang_vec_1d=x_vec,
                    start_wid=start_wid,
                    max_steps=vl + 14,
                    role_preds_1d=role_preds_1d,
                    causal_graph=causal_graph,
                    vocab=vocab,
                    punct_ids=punct_ids,
                )
            else:
                gen_ids, rep = decode_non_ar_v3(
                    guided_logits[0], vocab, max_steps=vl + 14, punct_ids=punct_ids
                )

            eff_len = max(min(vl, guided_logits.shape[1]), 1)
            mean_prob = F.softmax(guided_logits[0, :eff_len, :], dim=-1).mean(dim=0)
            x_vecs.append(F.normalize(x_vec.detach().cpu(), p=2, dim=-1))
            prob_vecs.append(F.normalize(mean_prob.detach().cpu(), p=2, dim=-1))
            got_s = vocab.decode(gen_ids)[:30]
            gen_texts.append(got_s)
            rows.append((q, node_name, exp_a[:30], got_s, rep))
            if not reset_each:
                prev_ctx.update(X, tvl)

    pair_sims = []
    n = len(samples_eval)
    for i in range(n):
        for j in range(i + 1, n):
            xs = float(F.cosine_similarity(x_vecs[i].unsqueeze(0), x_vecs[j].unsqueeze(0)).item())
            ps = float(F.cosine_similarity(prob_vecs[i].unsqueeze(0), prob_vecs[j].unsqueeze(0)).item())
            pair_sims.append((i + 1, j + 1, xs, ps))
    div_stats = compute_diversity_v3(gen_texts)
    return rows, pair_sims, div_stats


def print_probe_block(title: str, rows, pair_sims, div_stats):
    print(f"\n=== {title} | 多样性={div_stats} ===")
    for q, node_name, exp_s, got_s, rep in rows:
        print(f"[in ] ({node_name}) {q}")
        print(f"[exp] {exp_s}")
        print(f"[got] {got_s} | {rep}")
    for i, j, xs, ps in pair_sims:
        print(f"探针({i}) vs 探针({j}) | xiang_vec余弦={xs:+.4f} | 词表分布余弦={ps:+.4f}")


def module_grad_norm(module: nn.Module):
    total_sq = grad_count = 0.0
    grad_count = 0
    for p in module.parameters():
        if p.grad is not None:
            g = p.grad.detach().float()
            total_sq += g.norm(2).item() ** 2
            grad_count += 1
    return (total_sq ** 0.5), grad_count


def save_ckpt_v3(ckpt_path: str, payload: dict, pre_gate: dict, post_gate: dict, bypass_gate: bool = False):
    tmp_path = ckpt_path + ".tmp.pt"
    bak_path = ckpt_path + ".bak.pt"

    reasons = []
    if not bypass_gate:
        if post_gate["char_top1"] + 2.0 < pre_gate["char_top1"]:
            reasons.append(f"char_top1 下降 ({pre_gate['char_top1']} -> {post_gate['char_top1']})")
        if post_gate["known_char_top1"] + 2.0 < pre_gate["known_char_top1"]:
            reasons.append(f"known_char_top1 下降 ({pre_gate['known_char_top1']} -> {post_gate['known_char_top1']})")
        if post_gate["char_top5"] + 3.0 < pre_gate["char_top5"]:
            reasons.append(f"char_top5 下降 ({pre_gate['char_top5']} -> {post_gate['char_top5']})")
        if post_gate["bigram_acc"] + 3.0 < pre_gate["bigram_acc"]:
            reasons.append(f"bigram_acc 下降 ({pre_gate['bigram_acc']} -> {post_gate['bigram_acc']})")
        if post_gate["role_acc"] + 3.0 < pre_gate["role_acc"]:
            reasons.append(f"role_acc 下降 ({pre_gate['role_acc']} -> {post_gate['role_acc']})")

    if reasons:
        print(f"\n[rollback-guard] 触发回滚保护（{' ; '.join(reasons)}），保留原检查点 {ckpt_path}")
        return

    try:
        if os.path.exists(ckpt_path) and not os.path.exists(bak_path):
            shutil.copy2(ckpt_path, bak_path)
            print(f"[backup] 已创建原始备份 {bak_path}")
        torch.save(payload, tmp_path)
        loaded = torch.load(tmp_path, map_location="cpu", weights_only=False)
        assert isinstance(loaded, dict) and "model" in loaded, "检查点完整性校验失败"
        os.replace(tmp_path, ckpt_path)
        print(f"\n[saved-v3] {ckpt_path} @ step={payload['global_step']}")
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


# =========================================================
# 3. 集成 AR-GRU 基线对照（单文件内可直接 --mode ar-baseline）
# =========================================================
AR_PAD, AR_UNK, AR_BOS, AR_SEP, AR_EOS, AR_NSPECIAL = 0, 1, 2, 3, 4, 5


class ARVocab:
    def __init__(self, texts):
        chars = sorted(set("".join(texts)))
        self.c2i = {c: i + AR_NSPECIAL for i, c in enumerate(chars)}
        self.i2c = {i: c for c, i in self.c2i.items()}
        self.size = len(self.c2i) + AR_NSPECIAL

    def enc(self, s):
        return [self.c2i.get(c, AR_UNK) for c in s]

    def dec(self, ids):
        return "".join(self.i2c.get(i, "") for i in ids if i >= AR_NSPECIAL)


class ARGRU(nn.Module):
    def __init__(self, vocab_size, dim=256, layers=2, dropout=0.2):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, dim, padding_idx=AR_PAD)
        self.drop = nn.Dropout(dropout)
        self.gru = nn.GRU(dim, dim, layers, batch_first=True, dropout=dropout if layers > 1 else 0.0)
        self.ln = nn.LayerNorm(dim)
        self.out_bias = nn.Parameter(torch.zeros(vocab_size))

    def forward(self, x, h=None):
        o, h = self.gru(self.drop(self.emb(x)), h)
        o = self.ln(o)
        return o @ self.emb.weight.t() + self.out_bias, h


def _ar_build_ex(q, a, vocab, max_q=128, max_a=128):
    qi, ai = vocab.enc(q[:max_q]), vocab.enc(a[:max_a])
    seq = [AR_BOS] + qi + [AR_SEP] + ai + [AR_EOS]
    return {"x": seq[:-1], "y": seq[1:], "a0": len(qi) + 1}


def _ar_collate(batch):
    B = len(batch)
    T = max(len(b["x"]) for b in batch)
    x = torch.zeros(B, T, dtype=torch.long)
    y = torch.zeros(B, T, dtype=torch.long)
    m = torch.zeros(B, T, dtype=torch.bool)
    for i, b in enumerate(batch):
        n = len(b["x"])
        x[i, :n] = torch.tensor(b["x"])
        y[i, :n] = torch.tensor(b["y"])
        m[i, b["a0"]:n] = True
    return x, y, m


@torch.no_grad()
def _ar_eval(model, exs, bs=64):
    model.eval()
    nll_ch = 0.0
    n_ch = ok1 = ok5 = 0
    for i in range(0, len(exs), bs):
        x, y, m = _ar_collate(exs[i:i + bs])
        logits, _ = model(x)
        lp = F.log_softmax(logits, dim=-1)
        tl = lp.gather(-1, y.unsqueeze(-1)).squeeze(-1)
        ch = m & ~((y == AR_EOS) & m)
        nll_ch += -tl[ch].sum().item()
        n_ch += ch.sum().item()
        top5 = lp.topk(min(5, lp.shape[-1]), dim=-1).indices
        ok1 += ((top5[..., 0] == y) & ch).sum().item()
        ok5 += ((top5 == y.unsqueeze(-1)).any(dim=-1) & ch).sum().item()
    ce = nll_ch / max(n_ch, 1)
    return {"ce_chars": ce, "ppl": math.exp(min(ce, 20.0)), "top1": ok1 / max(n_ch, 1) * 100, "top5": ok5 / max(n_ch, 1) * 100}


def _ar_lm_baselines(train_pairs, hold_pairs, vocab, max_a=128):
    uni_c, bi_c, ctx_c = Counter(), Counter(), Counter()
    for _, a in train_pairs:
        prev = AR_SEP
        for c in vocab.enc(a[:max_a]):
            uni_c[c] += 1
            bi_c[(prev, c)] += 1
            ctx_c[prev] += 1
            prev = c
    tot = sum(uni_c.values())
    V = vocab.size
    nu = nb = 0.0
    n = 0
    for _, a in hold_pairs:
        prev = AR_SEP
        for c in vocab.enc(a[:max_a]):
            pu = (uni_c[c] + 1.0) / (tot + V)
            nu += -math.log(pu)
            nb += -math.log((bi_c[(prev, c)] + 2.0 * pu) / (ctx_c[prev] + 2.0))
            n += 1
            prev = c
    return nu / max(n, 1), nb / max(n, 1)


@torch.no_grad()
def _ar_generate(model, q, vocab, max_q=128, max_new=136, topk=8, temp=0.9):
    model.eval()
    seq = [AR_BOS] + vocab.enc(q[:max_q]) + [AR_SEP]
    logits, h = model(torch.tensor([seq]))
    cur = logits[0, -1]
    out = []
    for _ in range(max_new):
        l = cur.clone()
        l[AR_PAD] = l[AR_BOS] = l[AR_SEP] = -1e9
        if topk and topk > 0:
            v, idx = l.topk(min(topk, l.numel()))
            p = F.softmax(v / max(temp, 1e-3), dim=-1)
            nxt = int(idx[torch.multinomial(p, 1)].item())
        else:
            nxt = int(l.argmax().item())
        if nxt == AR_EOS:
            break
        out.append(nxt)
        logits, h = model(torch.tensor([[nxt]]), h)
        cur = logits[0, -1]
    return vocab.dec(out)


def run_ar_baseline_mode(args):
    train_path = args.train or os.path.join(args.base_dir, "v25_train.json")
    hold_path = args.holdout or os.path.join(args.base_dir, "v25_holdout.json")
    ckpt_path = args.ar_ckpt or os.path.join(args.base_dir, "ar_baseline_best.pt")

    train_pairs = load_pairs(train_path)
    hold_pairs = load_pairs(hold_path)
    assert train_pairs and hold_pairs, "缺少 train 或 holdout 数据"

    vocab = ARVocab([t for q, a in train_pairs for t in (q, a)])
    train_ex = [_ar_build_ex(q, a, vocab) for q, a in train_pairs]
    hold_ex = [_ar_build_ex(q, a, vocab) for q, a in hold_pairs]
    shuf_pairs = [(hold_pairs[(i + 1) % len(hold_pairs)][0], hold_pairs[i][1]) for i in range(len(hold_pairs))]
    shuf_ex = [_ar_build_ex(q, a, vocab) for q, a in shuf_pairs]

    model = ARGRU(vocab.size, dim=args.ar_dim, layers=args.ar_layers)
    if args.skip_train and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        print(f"[ar-baseline] 已跳过训练并载入 {ckpt_path}")
    elif not args.skip_train:
        opt = torch.optim.AdamW(model.parameters(), lr=args.ar_lr, weight_decay=1e-2)
        rng = random.Random(args.seed)
        best, best_state = 1e9, None
        t0 = time.time()
        step = 0
        while step < args.ar_steps:
            idx = list(range(len(train_ex)))
            rng.shuffle(idx)
            for i in range(0, len(idx), args.ar_bs):
                step += 1
                x, y, m = _ar_collate([train_ex[j] for j in idx[i:i + args.ar_bs]])
                logits, _ = model(x)
                loss = F.cross_entropy(logits[m], y[m])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                if step % args.ar_eval_every == 0 or step == args.ar_steps:
                    r = _ar_eval(model, hold_ex)
                    print(f"[ar step {step:05d}] loss={loss.item():.3f} hold_ce={r['ce_chars']:.3f} top1={r['top1']:.1f} | {time.time() - t0:.0f}s")
                    if r["ce_chars"] < best - 1e-4:
                        best = r["ce_chars"]
                        best_state = copy.deepcopy(model.state_dict())
                        tmp = ckpt_path + ".tmp"
                        torch.save({"model": best_state, "vocab": vocab.c2i, "best_ce": best}, tmp)
                        os.replace(tmp, ckpt_path)
                if step >= args.ar_steps:
                    break
        if best_state is not None:
            model.load_state_dict(best_state)

    final = _ar_eval(model, hold_ex)
    shuf = _ar_eval(model, shuf_ex)
    uni_ce, bi_ce = _ar_lm_baselines(train_pairs, hold_pairs, vocab)
    print("\n=== AR-GRU 同口径评测 ===")
    print(f"unigram={uni_ce:.3f} | bigram={bi_ce:.3f} | AR-GRU={final['ce_chars']:.3f} (top1={final['top1']:.1f}%, top5={final['top5']:.1f}%)")
    print(f"打乱问题后={shuf['ce_chars']:.3f} | 增益={shuf['ce_chars'] - final['ce_chars']:+.3f}")

    outs = [_ar_generate(model, q, vocab, topk=args.topk, temp=args.temp) for q, _ in hold_pairs[:args.gen_n]]
    print(f"生成多样性（top-{args.topk} T={args.temp}, n={len(outs)}）:", compute_diversity_v3(outs))


# =========================================================
# 4. V3 主流程
# =========================================================
def save_emergency_v256(path, model, relay, vocab, optimizer, global_step,
                         ctree, dbank, prev_ctx, causal_graph, unified_memory,
                         stage_ctrl, loss_hist, gnorm_hist, use_relay, stateful_stream):
    payload={"arch_version":V25_ARCH_VERSION,"global_step":int(global_step),"stage_cycle_steps":int(stage_ctrl.cycle_steps),
      "vocab_size":vocab.vocab_size,"vocab_char2id":dict(vocab.char2id),"language_ids":{"zh_modern":0,"zh_classical":1,"en":2,"ja":3},
      "model":{k:v.detach().cpu() for k,v in model.state_dict().items()},"relay":{k:v.detach().cpu() for k,v in relay.state_dict().items()},
      "optimizer":optimizer.state_dict(),"ctree":ctree.export_state(),"dbank":dbank.export_state(),"prev_ctx":prev_ctx.state.cpu(),
      "causal_graph":causal_graph.export_state(),"gscore":model.gscore.export_state(),"unified_memory":unified_memory.export_state(),
      "lr_loss_hist":list(loss_hist),"lr_gnorm_hist":list(gnorm_hist),"use_relay":bool(use_relay),"stateful_stream":bool(stateful_stream),"emergency_checkpoint":True}
    os.makedirs(os.path.dirname(os.path.abspath(path)),exist_ok=True)
    tmp=path+".periodic.tmp"; torch.save(payload,tmp)
    chk=torch.load(tmp,map_location="cpu",weights_only=False)
    if int(chk.get("arch_version",0))!=V25_ARCH_VERSION or "model" not in chk: raise RuntimeError("periodic checkpoint validation failed")
    os.replace(tmp,path)


def filter_holdout_overlap(train_pairs, holdout_pairs, threshold=0.94):
    """剔除与训练问题完全或高度近似的验证题，避免最直接的题面泄漏。"""
    import difflib
    buckets={}
    for q,_ in train_pairs:
        nq=_norm_text(q)
        if not nq: continue
        key=(nq[:2],len(nq)//8)
        buckets.setdefault(key,[]).append(nq)
    kept=[]; removed=[]
    for q,a in holdout_pairs:
        nq=_norm_text(q); key=(nq[:2],len(nq)//8)
        candidates=buckets.get(key,[])
        if not candidates:
            candidates=buckets.get((nq[:2],max(0,len(nq)//8-1)),[])+buckets.get((nq[:2],len(nq)//8+1),[])
        leak=False; best=0.0
        # 对超大桶采样最近 128 个，控制端侧审计开销。
        for tq in candidates[-128:]:
            ratio=difflib.SequenceMatcher(None,nq,tq,autojunk=False).ratio()
            best=max(best,ratio)
            if ratio>=threshold: leak=True; break
        if leak: removed.append({"question":q[:120],"similarity":round(best,4)})
        else: kept.append((q,a))
    return kept,removed


def run_v3_mode(args):
    seed = int(getattr(args, "seed", 42))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    base_dir = os.path.abspath(os.path.expanduser(args.base_dir or BASE_DIR))
    ckpt_path = args.ckpt or os.environ.get("UNIFIED_CKPT", os.path.join(base_dir, os.path.basename(DEFAULT_CKPT)))
    fresh = bool(getattr(args, "fresh", False))

    train_path = args.train or os.path.join(base_dir, os.path.basename(CFG["train_json"]))
    hold_path = args.holdout or os.path.join(base_dir, os.path.basename(CFG.get("holdout_json", "v25_holdout.json")))
    train_pairs = load_pairs(train_path)
    holdout_pairs = load_pairs(hold_path) if hold_path and os.path.exists(hold_path) else []
    if train_pairs:
        train_pairs, quality_report = audit_dataset_quality(train_pairs, getattr(args, "license_manifest", None))
        print("[data-quality]", json.dumps(quality_report, ensure_ascii=False)[:1800])
        if quality_report["license_status"] != "declared":
            print("[license-warning] 未发现可验证的授权清单；请勿据此推断数据允许商业训练。")
    if not train_pairs:
        raise FileNotFoundError(
            f"训练数据不存在、为空或格式错误：{train_path}。"
            "请使用 --train 指定 JSON 文件；格式为 [[问题,答案], ...]。"
        )
    if holdout_pairs:
        holdout_pairs, leaked = filter_holdout_overlap(train_pairs, holdout_pairs, threshold=0.94)
        if leaked:
            print(f"[data-warning] holdout 有 {len(leaked)} 条问题与训练题完全/高度近似，已剔除；示例={leaked[:3]}")

    has_ckpt = (not fresh) and os.path.exists(ckpt_path)
    st = None
    if has_ckpt:
        st = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
        if int(st.get("arch_version", 0)) < V25_ARCH_VERSION:
            print(f"[abort] 检查点架构版本={st.get('arch_version', 0)}，当前需要 v{V25_ARCH_VERSION}；递归树结构已升级，请备份旧检查点后使用 --fresh 重训。")
            return
        vocab, vocab_ok = build_vocab_with_ckpt_check(train_pairs, st)
        if not vocab_ok:
            print("[abort] 检查点缺少可信词表映射，已中止；禁止仅凭维度强行续训。")
            return
    else:
        vocab = CharVocab(_build_corpus_texts(train_pairs))
        reason = "--fresh 从头随机初始化" if fresh else f"未找到 {ckpt_path}，从头初始化"
        print(f"[fresh] {reason} | 词表 vocab_size={vocab.vocab_size}（含种子句）")

    cfg = dict(CFG)
    cfg["compute_budget_nodes"] = max(1, int(getattr(args, "compute_budget_nodes", cfg.get("compute_budget_nodes", 256))))
    if getattr(args, "batch_size", None): cfg["batch_size"] = max(1, int(args.batch_size))
    if getattr(args, "seq_max", None): cfg["seq_max"] = max(16, int(args.seq_max))
    if getattr(args, "num_threads", None): torch.set_num_threads(max(1, int(args.num_threads)))
    cfg["vocab_size"] = vocab.vocab_size
    pad_id = int(getattr(vocab, "pad", 0))
    punct_ids = get_punct_ids(vocab)

    holdout_unk_pct = compute_unk_ratio(holdout_pairs, vocab) if holdout_pairs else 0.0
    print(f"[data] train={len(train_pairs)} | holdout={len(holdout_pairs)} | holdout_unk_pct={holdout_unk_pct}%")
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as mf:
            mem_kb = {ln.split(":",1)[0]: int(ln.split(":",1)[1].strip().split()[0]) for ln in mf if ":" in ln}
        avail_mb = mem_kb.get("MemAvailable",0)//1024
        print(f"[runtime] device={DEVICE} | threads={torch.get_num_threads()} | MemAvailable≈{avail_mb}MB | batch={cfg['batch_size']} | seq_max={cfg['seq_max']}")
        if avail_mb and avail_mb < 1800 and cfg["batch_size"] > 1: print("[runtime-warning] 可用内存偏低，建议 --batch-size 1 --seq-max 128")
    except Exception:
        print(f"[runtime] device={DEVICE} | threads={torch.get_num_threads()} | batch={cfg['batch_size']} | seq_max={cfg['seq_max']}")

    seq_limit = int(cfg["seq_max"])
    trunc_train = sum(1 for q, a in train_pairs if max(len(q), len(a)) > seq_limit)
    trunc_hold = sum(1 for q, a in holdout_pairs if max(len(q), len(a)) > seq_limit)
    if trunc_train or trunc_hold:
        print(f"[data-warning] 超长样本将按 seq_max={seq_limit} 截断：train={trunc_train}, holdout={trunc_hold}；请先切分长文，避免静默丢失尾部信息。")
    train_loader = make_loader(train_pairs, vocab, cfg, shuffle=True)
    if train_loader is None or len(train_loader.dataset) == 0:
        raise ValueError("训练样本经解析后为空；请检查数据格式和标签构建。")
    holdout_loader = make_loader(holdout_pairs, vocab, cfg, shuffle=False) if holdout_pairs else None
    if holdout_loader is None:
        print("[data-warning] 未提供独立 holdout；训练集指标不能证明泛化能力，保存门控仅能作弱保护。")

    saved_cycle = int(st.get("stage_cycle_steps", 300)) if isinstance(st, dict) else 300
    cycle_steps = int(args.stage_cycle_steps or saved_cycle)
    stage_ctrl = StageEvolutionController(cycle_steps=cycle_steps)
    char_prior, trans_bias = build_lexicon_prior(train_pairs, vocab, top_k=384, scale=1.25)
    inner = XiangModelV25Patched(cfg).to(DEVICE)
    model = StageEvolvingModel(inner, char_prior, trans_bias, stage_ctrl).to(DEVICE)
    relay = WordRelayHead(cfg["vocab_size"], cfg["dim"]).to(DEVICE)

    ctree = ConceptMemoryTree(cfg["dim"], max_items_per_node=64)
    dbank = DetailMemoryBank(cfg["dim"], num_nodes=8, top_k_slots=4, max_entries_per_node=48)
    prev_ctx = PrevContextSlot(cfg["dim"], decay=0.55)
    unified_memory = UnifiedCognitiveMemory(cfg["dim"], max_evidence=args.memory_max_evidence, max_recursive_nodes=args.memory_max_tree_nodes)
    causal_graph = CausalStructureGraph(num_roles=16)
    causal_graph.register_cues(vocab)

    global_step = 0
    if has_ckpt:
        cur_msd = model.state_dict()
        saved = st.get("model", {})
        required_keys = (
            "inner.encoder.token_emb.weight",
            "inner.encoder.gram_emb.weight",
            "inner.encoder.role_emb.weight",
            "inner.decoder.word_head.weight",
            "inner.transition.vq.embedding.weight",
        )
        missing_core = [k for k in required_keys if k not in saved or k not in cur_msd]
        mismatched_core = [
            k for k in required_keys
            if k in saved and k in cur_msd and tuple(saved[k].shape) != tuple(cur_msd[k].shape)
        ]
        if missing_core or mismatched_core:
            print(f"[abort] 检查点核心架构不兼容：missing={missing_core}, shape_mismatch={mismatched_core}")
            return
        loadable, shape_mismatch, ckpt_only = {}, [], []
        for k, v in saved.items():
            if k in ("char_prior", "trans_bias"):
                continue  # 先验由当前训练集重建，不加载旧语料的偏置
            if k not in cur_msd:
                ckpt_only.append(k); continue
            if cur_msd[k].shape != v.shape:
                shape_mismatch.append(f"{k} ckpt={tuple(v.shape)} -> model={tuple(cur_msd[k].shape)}"); continue
            loadable[k] = v
        missing_keys, unexpected = model.load_state_dict(loadable, strict=False)
        rebuilt_prior_keys = [k for k in missing_keys if k in ("char_prior", "trans_bias")]
        missing_keys = [k for k in missing_keys if k not in ("char_prior", "trans_bias")]
        if rebuilt_prior_keys:
            print(f"[checkpoint] 词典先验由当前训练语料重建：{rebuilt_prior_keys}")
        for k in ckpt_only:
            print(f"[ckpt-warn] 检查点有键、模型无对应层: {k}")
        for k in shape_mismatch:
            print(f"[ckpt-warn] 形状不符已跳过: {k}")
        print(f"[checkpoint] loaded={len(loadable)} 模型缺键={len(missing_keys)} 检查点多余={len(ckpt_only)} 形状不符={len(shape_mismatch)}")

        if "relay" in st:
            cur_rsd = relay.state_dict()
            r_bad = []
            for k, v in st["relay"].items():
                if k not in cur_rsd or cur_rsd[k].shape != v.shape:
                    r_bad.append(k)
            r_load = {k: v for k, v in st["relay"].items() if k in cur_rsd and cur_rsd[k].shape == v.shape}
            relay.load_state_dict(r_load, strict=False)
            for k in r_bad:
                print(f"[ckpt-warn] relay 层跳过: {k}")
        if "ctree" in st:
            ctree.load_state(st["ctree"])
        if "dbank" in st:
            dbank.load_state(st["dbank"])
        if "causal_graph" in st:
            causal_graph.load_state(st["causal_graph"])
        if "prev_ctx" in st:
            prev_ctx.state = st["prev_ctx"].cpu().float()
        if "gscore" in st:
            model.gscore.load_state(st["gscore"])
        if "unified_memory" in st:
            unified_memory.load_state(st["unified_memory"])
        saved_prev_ctx = prev_ctx.state.clone()
        global_step = int(st.get("global_step", 0))
        print(f"[v3-complete] loaded {ckpt_path} @ step={global_step}")
    else:
        saved_prev_ctx = prev_ctx.state.clone()
        print("[fresh] 未加载任何旧检查点，全部随机初始化")

    samples_eval = (holdout_pairs if holdout_pairs else train_pairs)[:args.probe_count]

    pre_train_m = eval_layers_v3(model, train_loader, vocab, global_step)
    pre_hold_m = eval_layers_v3(model, holdout_loader, vocab, global_step)
    print("\n=== 1. 微调前主干基线指标（不含外部记忆路由） ===")
    print("train_metrics  :", pre_train_m)
    print("holdout_metrics:", pre_hold_m)
    pre_lang_metrics = evaluate_by_language(model, holdout_pairs, vocab, cfg, global_step) if holdout_pairs else {}
    print("[holdout-by-language]", pre_lang_metrics if pre_lang_metrics else "无独立多语言 holdout")

    r_ind, s_ind, d_ind = run_probes_mode(
        model, relay, vocab, cfg, ctree, dbank, prev_ctx, causal_graph,
        punct_ids, samples_eval, global_step, cur_weight=0.65, reset_each=True,
        use_relay=args.use_relay,
    )
    print_probe_block("独立输入模式（reset_each=True, cur_weight=0.65）", r_ind, s_ind, d_ind)

    prev_ctx.state = saved_prev_ctx.clone()
    r_seq, s_seq, d_seq = run_probes_mode(
        model, relay, vocab, cfg, ctree, dbank, prev_ctx, causal_graph,
        punct_ids, samples_eval, global_step, cur_weight=0.65, reset_each=False,
        use_relay=args.use_relay,
    )
    print_probe_block("连续上下文模式（reset_each=False, cur_weight=0.65）", r_seq, s_seq, d_seq)
    prev_ctx.state = saved_prev_ctx.clone()

    for p in model.parameters():
        p.requires_grad = True
    for p in relay.parameters():
        p.requires_grad = True

    enc_params = list(model.encoder.parameters())
    enc_ids = {id(p) for p in enc_params}
    other_params = [p for p in model.parameters() if p.requires_grad and id(p) not in enc_ids]
    if args.use_relay:
        other_params += list(relay.parameters())
    else:
        for p in relay.parameters():
            p.requires_grad = False
    enc_base = cfg["lr"] * 0.35
    other_base = cfg["lr"]
    opt = torch.optim.AdamW(
        [
            {"params": enc_params, "lr": enc_base},
            {"params": other_params, "lr": other_base},
        ],
        weight_decay=1e-5,
    )
    base_lrs = [enc_base, other_base]
    ad_win = int(cfg.get("lr_adapt_window", 16))
    loss_hist = deque(maxlen=ad_win)
    gnorm_hist = deque(maxlen=ad_win)
    if has_ckpt and isinstance(st.get("optimizer"), dict):
        try:
            opt.load_state_dict(st["optimizer"])
            print("[optimizer] 已恢复优化器状态")
        except Exception as exc:
            print(f"[optimizer-warn] 优化器状态不兼容，改为重新初始化：{exc}")
    if has_ckpt:
        for value in st.get("lr_loss_hist", []):
            if isinstance(value, (int, float)) and math.isfinite(float(value)):
                loss_hist.append(float(value))
        for value in st.get("lr_gnorm_hist", []):
            if isinstance(value, (int, float)) and math.isfinite(float(value)):
                gnorm_hist.append(float(value))
    lr_warmup = int(cfg.get("lr_warmup", 20))
    lr_min = float(cfg.get("lr_min_ratio", 0.1))
    lr_cycle = max(stage_ctrl.cycle_steps, 1)
    # ④ 信噪比自适应 lr 窗口与保护区间
    ad_lo = float(cfg.get("lr_adapt_min", 0.5))
    ad_hi = float(cfg.get("lr_adapt_max", 1.5))
    ad_enabled = bool(cfg.get("lr_adapt", True))

    steps_n = args.steps
    done = 0
    model.train()
    relay.train()
    print(f"\n=== 2. 安全联合微调（{steps_n} 步） ===")
    while done < steps_n and train_loader is not None:
        for batch in train_loader:
            (in_tok, in_pos, in_gram, in_role, in_lang,
             out_tok, out_pos, out_gram, out_role, out_lang) = [b.to(DEVICE) for b in batch]

            B = in_tok.shape[0]
            valid_lens = (in_tok != pad_id).sum(dim=1)
            # 数据集没有 conversation_id，且 DataLoader shuffle=True；
            # 不允许把随机上一个 batch 当作当前样本的对话上下文。
            prev_ctx.reset()
            causal_graph.observe_batch(in_role)

            stage_info = stage_ctrl.state(global_step + done)
            allow_write = bool(stage_info["allow_write"])
            mem_weight = float(stage_info["mem_weight"])
            # A: 阶段感知 lr 退火（warmup + cosine；stage 倍率预留，默认 1.0）
            stage_mult = float(stage_info.get("lr_mult", 1.0))
            cos_ratio = lr_cosine_ratio(global_step + done, lr_warmup, lr_cycle, lr_min) * stage_mult
            adapt, lr_src = (
                lr_adaptive_multiplier(loss_hist, gnorm_hist, ad_win, ad_lo, ad_hi)
                if ad_enabled else (1.0, "cosine")
            )
            lr_ratio = cos_ratio * adapt
            for g, base in zip(opt.param_groups, base_lrs):
                g["lr"] = base * lr_ratio
            X_pre, recur_stats = model.encode_x(in_tok, in_pos, in_gram, in_role, in_lang)
            xiang_vecs = []
            src_w_accum = None
            batch_dbias = torch.zeros(cfg["vocab_size"], dtype=torch.float32, device=DEVICE)
            for b in range(B):
                vl = int(valid_lens[b].item())
                lang_val = int(in_lang[b, 0].item())
                slot = ctree.route_cid(lang_val, vl)
                cur_vec = X_pre[b, :vl].mean(dim=0)
                q_text_meta = vocab.decode(in_tok[b, :vl].detach().cpu().tolist())
                al_meta = int((out_tok[b] != pad_id).sum().item())
                a_text_meta = vocab.decode(out_tok[b, :al_meta].detach().cpu().tolist())
                evidence_text_meta = (q_text_meta + " => " + a_text_meta).strip()
                object_id_meta = _stable_id("trainobj", _norm_text(q_text_meta))
                evidence_id_meta = _stable_id("evidence", "model", os.path.basename(train_path), _norm_text(evidence_text_meta))
                stage_key_meta = ("model", object_id_meta)
                stage_index_meta = len(unified_memory.objects.get(stage_key_meta, [])) + 1
                stage_id_meta = _stable_id("stage", "model", object_id_meta, stage_index_meta, evidence_id_meta)
                identity_meta = {"object_id": object_id_meta, "evidence_id": evidence_id_meta,
                                 "stage_id": stage_id_meta, "source": os.path.basename(train_path),
                                 "user_id": "__model__", "session_id": "training"}
                if not args.stateful_stream:
                    model.gscore.ssm.reset()
                global_vec = model.gscore(cur_vec, slot, write=allow_write, metadata=identity_meta)
                with torch.no_grad():
                    _, d_bias, _, sources = build_xiang_vec(
                        X_pre[b].detach(), lang_val, vl,
                        ctree, dbank, prev_ctx, mem_weight, cfg["vocab_size"], DEVICE,
                    )
                batch_dbias = batch_dbias + (d_bias / max(B, 1))
                fused, src_w = model.gscore.fuse_sources(
                    sources["pv"], sources["mv"], sources["dv"], sources["pctx"],
                    global_vec, mem_weight=mem_weight,
                )
                model_memory_vec, _ = unified_memory.retrieve(
                    vector=cur_vec, user_id="__model__", top_k=8, device=DEVICE
                )
                fused = fused + 0.20 * model_memory_vec
                src_w_accum = src_w if src_w_accum is None else src_w_accum + src_w
                xiang_vecs.append(build_input_aware_xiang(X_pre[b], vl, fused, cur_weight=0.65))
            xiang_batch = torch.stack(xiang_vecs, dim=0)

            orig_decoder = model.inner.decoder
            holder = {}
            model.inner.decoder = _V3DecGuarded(
                orig_decoder, xiang_batch, batch_dbias,
                relay if args.use_relay else None,
                out_tok, in_tok, pad_id, holder,
            )
            opt.zero_grad(set_to_none=True)
            try:
                total, losses, info = model(
                    in_tok, in_pos, in_gram, in_role, in_lang,
                    out_tok, out_pos, out_gram, out_role,
                    beta=0.15, crystal=None, step=global_step + done,
                )
            finally:
                model.inner.decoder = orig_decoder

            logits_now = holder.get("logits", info["out"]["word_logits"])
            role_logits_now = holder.get("role_logits", info["out"].get("role_logits"))
            V = logits_now.shape[-1] if logits_now is not None else cfg["vocab_size"]

            char_ce = (
                F.cross_entropy(logits_now.reshape(-1, V), out_tok.reshape(-1), ignore_index=pad_id)
                if logits_now is not None else torch.tensor(0.0, device=DEVICE)
            )
            if role_logits_now is not None:
                R = role_logits_now.shape[-1]
                r_mask = (out_tok != pad_id) & (out_role > 0) & (out_role < R)
                role_ce = (
                    F.cross_entropy(role_logits_now[r_mask], out_role[r_mask].long())
                    if r_mask.any() else torch.tensor(0.0, device=DEVICE)
                )
            else:
                role_ce = torch.tensor(0.0, device=DEVICE)

            if logits_now is not None:
                if args.use_relay:
                    colloc_l, punct_l = compute_aux_losses(logits_now, out_tok, punct_ids, DEVICE)
                else:
                    colloc_l = torch.tensor(0.0, device=DEVICE)
                    _, punct_l = compute_aux_losses(logits_now, out_tok, punct_ids, DEVICE)
            else:
                colloc_l = torch.tensor(0.0, device=DEVICE)
                punct_l = torch.tensor(0.0, device=DEVICE)

            consist = cfg["tree_consist_w"] * recur_stats["consist_loss"]
            depth_pen = cfg["depth_penalty_w"] * recur_stats["depth_penalty"]
            # total 已包含带上下文/词典先验的 word loss、POS/GRAM/ROLE、层级与 VQ 损失；
            # char_ce/role_ce 仅作日志，不重复叠加同一监督，避免主任务被无意加权两次。
            loss_v3 = total + 0.20 * colloc_l + 0.20 * punct_l + consist + depth_pen
            loss_v3.backward()

            log_now = ((done + 1) % 20 == 0) or ((done + 1) == steps_n)
            if log_now:
                r_gnorm, r_gcnt = module_grad_norm(relay)
                relay_before = [p.detach().clone() for p in relay.parameters()]

            gnorm = torch.nn.utils.clip_grad_norm_(enc_params + other_params, 0.5)
            opt.step()

            # 阶段记忆：训练样本完成本步更新后才沉淀；评测/探针绝不写入。
            # 本 batch 的检索发生在写入之前，避免当前样本立即命中自身造成虚高。
            if allow_write:
                with torch.no_grad():
                    for b in range(B):
                        vl = int(valid_lens[b].item())
                        if vl <= 0:
                            continue
                        lang_val = int(in_lang[b, 0].item())
                        slot = ctree.route_cid(lang_val, vl)
                        q_text = vocab.decode(in_tok[b, :vl].detach().cpu().tolist())
                        al = int((out_tok[b] != pad_id).sum().item())
                        a_text = vocab.decode(out_tok[b, :al].detach().cpu().tolist())
                        if q_text.strip():
                            obs = unified_memory.observe(
                                text=(q_text + " => " + a_text).strip(),
                                vector=X_pre[b, :vl].detach().mean(dim=0),
                                user_id="__model__", session_id="training",
                                source=os.path.basename(train_path),
                                object_id=_stable_id("trainobj", _norm_text(q_text)),
                                confidence=0.55, reliability=0.65,
                                rationale="supervised training pair; not an independently verified causal fact",
                                tree_vectors=[lvl[b] for lvl in recur_stats.get("tree_nodes", [])],
                            )
                            causal_graph.sync_evidence(unified_memory, obs["evidence_id"])
                            meta = {"object_id": obs["object_id"], "evidence_id": obs["evidence_id"], "stage_id": obs["stage_id"], "concept_id": obs["concept_id"]}
                            ctree.record(X_pre[b].detach(), lang_val, vl, metadata=meta)
                            dbank.record_detail(slot, X_pre[b].detach(), in_tok[b], vl, punct_ids, metadata=meta)

            # 定期治理统一概念树；证据身份不变，拆分/合并后 concept_id 回写账本。
            concept_every=max(0,int(getattr(args,"concept_maintain_every",100)))
            if allow_write and concept_every>0 and (global_step+done+1)%concept_every==0:
                concept_report=unified_memory.maintain_concepts(scope="model")
                print(f"[concept-maintain] step={global_step+done+1} active={concept_report['active_concepts']} changes={len(concept_report['changes'])}")

            # 按阶段计划重置/重启长期未使用的 VQ code，避免 usage 计数无限累积。
            restart_every = max(1, int(stage_info.get("restart_interval", 80)))
            if (global_step + done + 1) % restart_every == 0:
                try:
                    model.inner.transition.vq.restart_dead_codes(
                        X_pre.detach(), valid_mask=(in_tok != pad_id)
                    )
                except TypeError:
                    model.inner.transition.vq.restart_dead_codes(X_pre.detach())

            # 训练数据没有会话 ID；随机打乱样本不能写入“前文上下文槽”。
            # 该槽仅在真实连续会话推理时更新，训练阶段保持为空以防跨样本污染。

            loss_hist.append(loss_v3.item())
            gnorm_hist.append(float(gnorm.detach().item()) if torch.is_tensor(gnorm) else float(gnorm))

            done += 1
            save_every=max(1,int(getattr(args,"save_every",100)))
            if not getattr(args,"dry_run",False) and (global_step+done)%save_every==0:
                recovery_path = ckpt_path + ".recovery.pt"
                save_emergency_v256(recovery_path,model,relay,vocab,opt,global_step+done,ctree,dbank,prev_ctx,causal_graph,unified_memory,stage_ctrl,loss_hist,gnorm_hist,args.use_relay,args.stateful_stream)
                print(f"[periodic-checkpoint] step={global_step+done} -> {recovery_path} (需用 --ckpt 指定恢复)")
            if log_now:
                relay_delta = (
                    sum((p.detach() - old).float().norm(2).item() ** 2 for old, p in zip(relay_before, relay.parameters()))
                    ** 0.5
                )
                src_w_accum = src_w_accum / max(B, 1) if src_w_accum is not None else None
                src_str = (
                    "concept/detail_ctx/transient/vault/global=" + "/".join(f"{w:.2f}" for w in src_w_accum.tolist())
                    if src_w_accum is not None else ""
                )
                print(
                    f"[v3 {done:03d}/{steps_n}] loss={loss_v3.item():.3f} "
                    f"char={char_ce.item():.3f} role={role_ce.item():.3f} | "
                    f"[tree] depth={recur_stats['mean_depth']:.2f} halt={recur_stats['halt_rate']:.2f} budget={recur_stats.get('budget_nodes', 0)} "
                    f"vault_hit={model.gscore.last_vault_hit:.2f} | {src_str} | "
                    f"[lr] {lr_src} adapt={adapt:.2f} | "
                    + (f"[relay-update] delta={relay_delta:.6e}" if args.use_relay else "[relay] disabled; non-AR main path")
                )
            if done >= steps_n:
                break

    post_train_m = eval_layers_v3(model, train_loader, vocab, global_step + done)
    post_hold_m = eval_layers_v3(model, holdout_loader, vocab, global_step + done)
    print("\n=== 3. 微调后主干基线复测（不含外部记忆路由） ===")
    print("train_metrics  :", pre_train_m, "->", post_train_m)
    print("holdout_metrics:", pre_hold_m, "->", post_hold_m)
    post_lang_metrics = evaluate_by_language(model, holdout_pairs, vocab, cfg, global_step + done) if holdout_pairs else {}
    print("[holdout-by-language-after]", post_lang_metrics if post_lang_metrics else "无独立多语言 holdout")

    prev_ctx.state = saved_prev_ctx.clone()
    r_post, s_post, d_post = run_probes_mode(
        model, relay, vocab, cfg, ctree, dbank, prev_ctx, causal_graph,
        punct_ids, samples_eval, global_step + done, cur_weight=0.65, reset_each=True,
        use_relay=args.use_relay,
    )
    print_probe_block("微调后独立输入抽检（reset_each=True, cur_weight=0.65）", r_post, s_post, d_post)

    if args.dry_run or os.environ.get("DRY_RUN", "0") == "1":
        print("\n[dry-run] 已跳过检查点保存，未修改磁盘文件。")
        return

    gate_pre = pre_hold_m if pre_hold_m is not None else pre_train_m
    gate_post = post_hold_m if post_hold_m is not None else post_train_m
    calibration = calibrate_temperature(model, holdout_loader) if holdout_loader is not None else {"temperature": 1.0, "ece": None, "nll": None, "samples": 0}
    print("[uncertainty-calibration]", calibration)

    st_save = dict(st or {})
    st_save["arch_version"] = V25_ARCH_VERSION
    st_save["global_step"] = global_step + done
    def _file_sha(path):
        if not path or not os.path.isfile(path): return None
        h=hashlib.sha256()
        with open(path,"rb") as fh:
            for chunk in iter(lambda:fh.read(1024*1024),b""): h.update(chunk)
        return h.hexdigest()
    st_save["data_provenance"] = {"train_path": train_path, "train_sha256": _file_sha(train_path),
                                  "holdout_path": hold_path if holdout_pairs else None,
                                  "holdout_sha256": _file_sha(hold_path) if holdout_pairs else None,
                                  "license_manifest": getattr(args,"license_manifest",None),
                                  "license_status": quality_report.get("license_status","unknown_requires_manual_audit")}
    st_save["holdout_by_language"] = post_lang_metrics
    st_save["calibration"] = calibration
    st_save["stage_cycle_steps"] = stage_ctrl.cycle_steps
    st_save["vocab_size"] = vocab.vocab_size
    st_save["language_ids"] = {"zh_modern": 0, "zh_classical": 1, "en": 2, "ja": 3}
    st_save["vocab_char2id"] = dict(vocab.char2id)
    st_save["model"] = {k: v.cpu() for k, v in model.state_dict().items()}
    st_save["relay"] = {k: v.cpu() for k, v in relay.state_dict().items()}
    st_save["ctree"] = ctree.export_state()
    st_save["dbank"] = dbank.export_state()
    st_save["causal_graph"] = causal_graph.export_state()
    st_save["prev_ctx"] = prev_ctx.state.cpu().float()
    st_save["gscore"] = model.gscore.export_state()
    st_save["unified_memory"] = unified_memory.export_state()
    st_save["optimizer"] = opt.state_dict()
    st_save["use_relay"] = bool(args.use_relay)
    st_save["stateful_stream"] = bool(args.stateful_stream)
    if not args.stateful_stream:
        model.gscore.ssm.reset()
    st_save["lr_loss_hist"] = list(loss_hist)
    st_save["lr_gnorm_hist"] = list(gnorm_hist)
    os.makedirs(os.path.dirname(os.path.abspath(ckpt_path)), exist_ok=True)
    save_ckpt_v3(ckpt_path, st_save, gate_pre, gate_post, bypass_gate=fresh)



def run_infer_mode(args):
    """加载 V3 检查点，对单条文本执行非自回归推理；默认不写入任何记忆。"""
    ckpt_path = args.ckpt or os.environ.get(
        "UNIFIED_CKPT",
        os.path.join(os.path.abspath(os.path.expanduser(args.base_dir or BASE_DIR)),
                     os.path.basename(DEFAULT_CKPT)),
    )
    if not args.text or not args.text.strip():
        raise ValueError("推理模式必须通过 --text 提供非空输入。")
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"找不到检查点：{ckpt_path}")

    st = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    if not isinstance(st, dict) or not isinstance(st.get("model"), dict):
        raise ValueError("检查点格式不正确：缺少 model state_dict。")
    if int(st.get("arch_version", 0)) < V25_ARCH_VERSION:
        raise ValueError(f"检查点架构版本={st.get('arch_version', 0)}，当前需要 v{V25_ARCH_VERSION}；请使用 v25.6 新架构重新训练。")
    vocab, vocab_ok = build_vocab_with_ckpt_check([], st)
    if not vocab_ok:
        raise ValueError("检查点没有可信词表映射，不能安全推理。")

    cfg = dict(CFG)
    cfg["compute_budget_nodes"] = max(1, int(getattr(args, "compute_budget_nodes", cfg.get("compute_budget_nodes", 256))))
    if getattr(args, "batch_size", None): cfg["batch_size"] = max(1, int(args.batch_size))
    if getattr(args, "seq_max", None): cfg["seq_max"] = max(16, int(args.seq_max))
    if getattr(args, "num_threads", None): torch.set_num_threads(max(1, int(args.num_threads)))
    cfg["vocab_size"] = vocab.vocab_size
    stage_ctrl = StageEvolutionController(cycle_steps=int(st.get("stage_cycle_steps", 300)))
    saved_prior = st["model"].get("char_prior", torch.zeros(vocab.vocab_size))
    saved_trans = st["model"].get("trans_bias", torch.zeros((0, 3)))
    if saved_trans.ndim == 2 and tuple(saved_trans.shape) == (vocab.vocab_size, vocab.vocab_size):
        nz = (saved_trans != 0).nonzero(as_tuple=False)
        if nz.numel():
            saved_trans = torch.cat([
                nz.float(), saved_trans[nz[:, 0], nz[:, 1]].float().unsqueeze(1)
            ], dim=1)
        else:
            saved_trans = torch.zeros((0, 3), dtype=torch.float32)
    model = StageEvolvingModel(
        XiangModelV25Patched(cfg), saved_prior.float(), saved_trans.float(), stage_ctrl
    ).to(DEVICE)

    current = model.state_dict()
    saved = st["model"]
    required = (
        "inner.encoder.token_emb.weight",
        "inner.encoder.gram_emb.weight",
        "inner.encoder.role_emb.weight",
        "inner.decoder.word_head.weight",
        "inner.transition.vq.embedding.weight",
    )
    bad = [
        k for k in required
        if k not in saved or k not in current or tuple(saved[k].shape) != tuple(current[k].shape)
    ]
    if bad:
        raise ValueError(f"检查点与当前模型架构不兼容：{bad}")
    model.load_state_dict(saved, strict=False)

    relay = WordRelayHead(vocab.vocab_size, cfg["dim"]).to(DEVICE)
    if "relay" in st:
        relay.load_state_dict(st["relay"], strict=False)
    use_relay = bool(st.get("use_relay", False))

    ctree = ConceptMemoryTree(cfg["dim"], max_items_per_node=64)
    dbank = DetailMemoryBank(cfg["dim"], num_nodes=8, top_k_slots=4, max_entries_per_node=48)
    prev_ctx = PrevContextSlot(cfg["dim"], decay=0.55)
    causal_graph = CausalStructureGraph(num_roles=16)
    causal_graph.register_cues(vocab)
    if "ctree" in st:
        ctree.load_state(st["ctree"])
    if "dbank" in st:
        dbank.load_state(st["dbank"])
    if "prev_ctx" in st:
        prev_ctx.state = st["prev_ctx"].cpu().float()
    if "causal_graph" in st:
        causal_graph.load_state(st["causal_graph"])
    if "gscore" in st:
        model.gscore.load_state(st["gscore"])
    unified_memory = UnifiedCognitiveMemory(cfg["dim"], max_evidence=args.memory_max_evidence, max_recursive_nodes=args.memory_max_tree_nodes)
    if "unified_memory" in st:
        unified_memory.load_state(st["unified_memory"])
    if args.memory_state and os.path.isfile(args.memory_state):
        mem_state = torch.load(args.memory_state, map_location="cpu", weights_only=False)
        unified_memory.merge_state(mem_state)
        for eid in list(unified_memory.evidence.keys()):
            causal_graph.sync_evidence(unified_memory, eid)

    model.eval()
    relay.eval()
    tin, tpos, tgram, trole, tlang, tvl = text_to_tensors_v3(
        args.text.strip(), vocab, cfg, DEVICE
    )
    valid_len = int(tvl[0].item())
    lang_val = int(tlang[0, 0].item())
    if not bool(st.get("stateful_stream", False)):
        model.gscore.ssm.reset()

    with torch.no_grad():
        X, recur_stats = model.encode_x(tin, tpos, tgram, trole, tlang)
        X_levels, _ = model.hier(X)
        _, Y_quant, _, _ = model.transition(X, 0.15, valid_mask=(tin != 0))

        slot = ctree.route_cid(lang_val, valid_len)
        cur_vec = X[0, :valid_len].mean(dim=0)
        global_vec = model.gscore(cur_vec, slot, write=False)
        stage_info = stage_ctrl.state(int(st.get("global_step", 0)))
        _, detail_bias, node_name, sources = build_xiang_vec(
            X[0], lang_val, valid_len, ctree, dbank, prev_ctx,
            stage_info["mem_weight"], vocab.vocab_size, DEVICE,
        )
        xiang_vec, _ = model.gscore.fuse_sources(
            sources["pv"], sources["mv"], sources["dv"], sources["pctx"],
            global_vec, mem_weight=stage_info["mem_weight"],
        )
        unified_vec, unified_hits = unified_memory.retrieve(
            vector=cur_vec, user_id=args.user_id, session_id=args.session_id,
            top_k=8, device=DEVICE,
        )
        xiang_vec = xiang_vec + 0.20 * unified_vec
        xiang_vec = build_input_aware_xiang(X[0], valid_len, xiang_vec, cur_weight=0.65)

        out_d = model.decoder(Y_quant, X_levels, crystal_vec=xiang_vec.unsqueeze(0))
        logits, _ = model._apply_prior_to_logits(
            out_d["word_logits"] + 0.20 * detail_bias.unsqueeze(0).unsqueeze(0),
            tin, step=int(st.get("global_step", 0)),
        )
        calibration = st.get("calibration", {})
        temperature = float(calibration.get("temperature", 1.0)) if isinstance(calibration, dict) else 1.0
        logits = logits / max(temperature, 0.05)
        role_preds = out_d["role_logits"].argmax(dim=-1)[0]
        punct_ids = get_punct_ids(vocab)
        if use_relay:
            start_wid = int(tin[0, max(valid_len - 1, 0)].item())
            gen_ids, decode_stats = decode_phrase_v3(
                relay, logits[0], xiang_vec, start_wid, valid_len + 14,
                role_preds, causal_graph, vocab, punct_ids,
            )
        else:
            gen_ids, decode_stats = decode_non_ar_v3(
                logits[0], vocab, valid_len + 14, punct_ids,
                min_steps=args.min_gen_length, refine_rounds=args.refine_rounds,
                confidence_threshold=args.confidence_threshold, length_ratio=args.length_ratio,
            )

    if args.write_memory:
        if not args.memory_state:
            raise ValueError("--write-memory 必须同时指定 --memory-state，防止记忆写入无法持久化")
        if args.memory_action == "observe":
            obs = unified_memory.observe(
                text=args.text.strip(), vector=cur_vec, user_id=args.user_id,
                session_id=args.session_id, source=args.source, object_id=args.object_id,
                confidence=0.5, reliability=0.5,
                rationale="user-provided inference context; not externally verified",
                tree_vectors=[lvl[0] for lvl in recur_stats.get("tree_nodes", [])],
            )
            causal_graph.sync_evidence(unified_memory, obs["evidence_id"])
        elif args.memory_action == "review":
            if not args.evidence_id: raise ValueError("review 需要 --evidence-id")
            obs = {"reviewed": unified_memory.review(args.evidence_id)}
        elif args.memory_action in ("support", "refute", "retain_both"):
            if not args.evidence_id: raise ValueError("仲裁需要 --evidence-id")
            obs = {"arbitrated": unified_memory.arbitrate(args.evidence_id, args.memory_action)}
        elif args.memory_action == "rollback":
            if not args.evidence_id: raise ValueError("rollback 需要 --evidence-id")
            obs = {"rolled_back": unified_memory.rollback(args.evidence_id)}
        else:
            obs = {"expired": unified_memory.expire()}
        if args.maintain_concepts:
            obs["concept_maintenance"] = unified_memory.maintain_concepts()
        os.makedirs(os.path.dirname(os.path.abspath(args.memory_state)), exist_ok=True)
        tmp_mem = args.memory_state + ".tmp"
        torch.save(unified_memory.export_state(), tmp_mem)
        os.replace(tmp_mem, args.memory_state)
        print("[memory-action]", obs)
    print(f"[infer] step={int(st.get('global_step', 0))} | memory_node={node_name} | unified_hits={len(unified_hits)} | "
          f"tree_depth={recur_stats['mean_depth']:.2f} | decoder="
          f"{'AR-GRU' if use_relay else 'non-AR'}")
    print("[input]", args.text.strip())
    print("[output]", vocab.decode(gen_ids))
    print("[calibration]", st.get("calibration", {"temperature": 1.0, "status": "uncalibrated"}))
    print("[decode]", decode_stats)



# ============================================================
# V25.6 统一认知身份层：对象/证据/阶段/因果/概念/会话共用 ID
# ============================================================
import hashlib
import copy as _copy
from datetime import datetime, timezone


def _stable_id(prefix: str, *parts) -> str:
    raw = "\x1f".join(str(x) for x in parts)
    return prefix + "_" + hashlib.sha256(raw.encode("utf-8", "ignore")).hexdigest()[:24]


def _norm_text(text: str) -> str:
    return " ".join(str(text or "").strip().lower().split())


class UnifiedCognitiveMemory:
    """统一对象账本。所有子结构引用相同 object_id/evidence_id；支持隔离、冲突、复习、过期和回滚。

    说明：因果边是由明确语言线索抽取的候选关系，必须经过后续验证，不能等同于已证实因果。
    """
    def __init__(self, dim: int, concept_threshold: float = 0.72, evidence_ttl_days: int = 3650,
                 max_evidence: int = 5000, max_recursive_nodes: int = 40000):
        self.dim = int(dim)
        self.concept_threshold = float(concept_threshold)
        self.evidence_ttl_days = int(evidence_ttl_days)
        self.max_evidence = max(1, int(max_evidence))
        self.max_recursive_nodes = max(1, int(max_recursive_nodes))
        self.objects = {}          # (scope, object_id) -> stage ledger
        self.evidence = {}         # evidence_id -> canonical evidence
        self.concepts = {}         # concept_id -> {prototype, evidence_ids, parent}
        self.causal_edges = {}     # edge_id -> provenance-bearing edge
        self.recursive_nodes = {}  # node_id -> tree node linked to object/evidence/stage
        self.sessions = {}         # (user_id, session_id) -> ordered context ids
        self.snapshots = {}        # rollback snapshots by evidence_id
        self.audit_log = []
        self.causal_models = {}
        self.causal_experiments = {}

    @staticmethod
    def _scope(user_id):
        return "model" if user_id == "__model__" else "user:" + str(user_id or "local")

    def _find_concept(self, vec, scope):
        v = F.normalize(vec.detach().float().cpu(), dim=0)
        best_id, best_sim = None, -1.0
        for cid, node in self.concepts.items():
            if node["scope"] != scope:
                continue
            p = node["prototype"]
            sim = float(F.cosine_similarity(v[None], p[None], dim=-1).item())
            if sim > best_sim:
                best_id, best_sim = cid, sim
        if best_id is None or best_sim < self.concept_threshold:
            cid = _stable_id("concept", scope, len(self.concepts), v.numpy().tobytes().hex()[:64])
            parent_id = best_id if best_id is not None and best_sim >= 0.25 else None
            self.concepts[cid] = {"scope": scope, "prototype": v.clone(), "evidence_ids": [], "parent": parent_id, "count": 0}
            return cid, best_sim, True
        node = self.concepts[best_id]
        n = max(1, int(node["count"]))
        node["prototype"] = F.normalize((node["prototype"] * n + v) / (n + 1), dim=0)
        node["count"] = n + 1
        return best_id, best_sim, False

    def _extract_candidate_edges(self, text, evidence_id, object_id, scope):
        """只抽取显式因果连接词形成的候选边，处理常见方向，不声称因果发现。"""
        import re
        t = str(text)
        low = t.lower()
        cause = effect = cue = None
        patterns = [
            (r"因为(.+?)导致(.+)", "因为…导致", 1, 2),
            (r"因为(.+?)所以(.+)", "因为…所以", 1, 2),
            (r"(.+?)导致(.+)", "导致", 1, 2),
            (r"(.+?)造成(.+)", "造成", 1, 2),
            (r"(.+?)使得(.+)", "使得", 1, 2),
            (r"(.+?)因为(.+)", "因为", 2, 1),
            (r"(.+?)because of (.+)", "because of", 2, 1),
            (r"(.+?)because (.+)", "because", 2, 1),
            (r"because (.+?)[,，;；](.+)", "because", 1, 2),
            (r"(.+?)(?:therefore|thus)(.+)", "therefore/thus", 1, 2),
            (r"(.+?)ので(.+)", "ので", 1, 2),
            (r"(.+?)ため(.+)", "ため", 1, 2),
            (r"(.+?)だから(.+)", "だから", 1, 2),
        ]
        for pat, label, ci, ei in patterns:
            m = re.search(pat, low if "because" in pat or "therefore" in pat or "thus" in pat else t, flags=re.I)
            if not m: continue
            a, b = m.group(1).strip(" ，,。.;；"), m.group(2).strip(" ，,。.;；")
            cause, effect, cue = (a, b, label) if ci == 1 else (b, a, label)
            break
        if cause and effect:
            edge_id = _stable_id("edge", scope, evidence_id, cause, cue, effect)
            self.causal_edges[edge_id] = {
                "edge_id": edge_id, "source_object_id": object_id,
                "source_evidence_id": evidence_id, "cause_text": cause[:240],
                "effect_text": effect[:240], "cue": cue, "status": "candidate",
                "confidence": 0.35, "scope": scope,
            }

    def observe(self, *, text, vector, user_id="__model__", session_id="", source="unknown",
                object_id=None, evidence_id=None, confidence=0.5, reliability=0.5,
                rationale="", ttl_days=None, tree_vectors=None):
        text = str(text or "").strip()
        if not text:
            raise ValueError("evidence text must not be empty")
        scope = self._scope(user_id)
        object_id = object_id or _stable_id("object", scope, _norm_text(text))
        evidence_id = evidence_id or _stable_id("evidence", scope, source, _norm_text(text))
        if evidence_id in self.evidence:
            return {"object_id": object_id, "evidence_id": evidence_id, "duplicate": True,
                    "stage_id": self.evidence[evidence_id]["stage_id"]}
        requested_nodes = sum(int(v.shape[0]) if torch.is_tensor(v) and v.ndim > 1 else 1 for v in (tree_vectors or []))
        if len(self.evidence) >= self.max_evidence:
            raise MemoryError(f"统一证据账本达到 max_evidence={self.max_evidence}；请先导出归档，不会自动删除历史阶段。")
        if len(self.recursive_nodes) + requested_nodes > self.max_recursive_nodes:
            raise MemoryError(f"递归节点达到 max_recursive_nodes={self.max_recursive_nodes}；请先导出归档，不会自动删除历史阶段。")
        vec = F.normalize(vector.detach().float().cpu().reshape(-1), dim=0)
        if vec.numel() != self.dim:
            raise ValueError(f"evidence vector dim {vec.numel()} != {self.dim}")
        key = (scope, object_id)
        old = self.objects.get(key, [])
        # 语义相似但带显式否定/反向词的证据先标记冲突，不覆盖旧阶段。
        neg = ("不", "非", "未", "無", "没有", "不能", "not ", "never ", "no ", "ない", "ません")
        is_negative = any(x in text.lower() for x in neg)
        conflict_ids = []
        if old:
            for stage in old:
                for prior_id in stage["evidence_ids"]:
                    prior = self.evidence.get(prior_id)
                    if prior and prior.get("polarity") != ("negative" if is_negative else "positive"):
                        conflict_ids.append(prior_id)
        stage_id = _stable_id("stage", scope, object_id, len(old) + 1, evidence_id)
        concept_id, sim, created = self._find_concept(vec, scope)
        now = datetime.now(timezone.utc).isoformat()
        ttl = self.evidence_ttl_days if ttl_days is None else int(ttl_days)
        recursive_node_ids = []
        parent_ids = []
        if tree_vectors:
            for level, level_vectors in enumerate(tree_vectors):
                if not torch.is_tensor(level_vectors): level_vectors = torch.as_tensor(level_vectors)
                level_vectors = level_vectors.detach().float().cpu()
                if level_vectors.ndim == 1: level_vectors = level_vectors.unsqueeze(0)
                for idx, node_vec in enumerate(level_vectors):
                    node_id = _stable_id("rnode", evidence_id, level, idx)
                    parent_id = parent_ids[idx // 2] if level > 0 and idx // 2 < len(parent_ids) else None
                    self.recursive_nodes[node_id] = {
                        "node_id": node_id, "object_id": object_id, "evidence_id": evidence_id,
                        "stage_id": stage_id, "concept_id": concept_id, "scope": scope,
                        "session_id": str(session_id or ""), "level": level, "index": idx,
                        "parent_node_id": parent_id, "vector": F.normalize(node_vec.reshape(-1), dim=0),
                    }
                    recursive_node_ids.append(node_id)
                parent_ids = [_stable_id("rnode", evidence_id, level, i) for i in range(level_vectors.shape[0])]
        rec = {
            "evidence_id": evidence_id, "object_id": object_id, "stage_id": stage_id,
            "concept_id": concept_id, "scope": scope, "user_id": str(user_id),
            "session_id": str(session_id or ""), "source": str(source), "timestamp": now,
            "text": text, "rationale": str(rationale), "vector": vec,
            "confidence": float(max(0.0, min(1.0, confidence))),
            "reliability": float(max(0.0, min(1.0, reliability))),
            "polarity": "negative" if is_negative else "positive",
            "conflicts_with": list(conflict_ids), "status": "conflicted" if conflict_ids else "active",
            "expires_at": None if ttl <= 0 else (datetime.now(timezone.utc).timestamp() + ttl * 86400),
            "review_count": 0, "last_reviewed": None,
        }
        self.snapshots[evidence_id] = _copy.deepcopy(old)
        self.evidence[evidence_id] = rec
        self.concepts[concept_id]["evidence_ids"].append(evidence_id)
        self.objects.setdefault(key, []).append({
            "stage_id": stage_id, "stage_index": len(old) + 1,
            "evidence_ids": [evidence_id], "concept_id": concept_id,
            "象": {"text": text, "embedding": vec.clone()},
            "数": {"confidence": rec["confidence"], "reliability": rec["reliability"], "conflict_count": len(conflict_ids)},
            "理": {"rationale": str(rationale), "status": rec["status"], "conflicts_with": list(conflict_ids)},
            "递归树": {"node_ids": list(recursive_node_ids), "depth": len(tree_vectors or [])},
            "created_at": now,
        })
        if session_id:
            skey = (str(user_id), str(session_id))
            self.sessions.setdefault(skey, []).append(evidence_id)
            self.sessions[skey] = self.sessions[skey][-128:]
        self._extract_candidate_edges(text, evidence_id, object_id, scope)
        self.audit_log.append({"action": "observe", "evidence_id": evidence_id, "object_id": object_id, "stage_id": stage_id, "time": now})
        self.audit_log = self.audit_log[-10000:]
        return {"object_id": object_id, "evidence_id": evidence_id, "stage_id": stage_id,
                "concept_id": concept_id, "concept_created": created, "concept_similarity": sim,
                "conflicts_with": conflict_ids, "duplicate": False}

    def retrieve(self, *, vector, user_id="__model__", session_id="", top_k=8, device=None):
        q = F.normalize(vector.detach().float().cpu().reshape(-1), dim=0)
        scope = self._scope(user_id)
        allowed = {"model", scope}
        if session_id:
            allowed.add("session:" + str(user_id) + ":" + str(session_id))
        rows = []
        now = datetime.now(timezone.utc).timestamp()
        for eid, rec in self.evidence.items():
            if rec["scope"] not in allowed or rec["status"] in ("rolled_back", "refuted", "expired"):
                continue
            if rec["scope"].startswith("user:") and rec.get("session_id"):
                long_term = rec.get("source") in ("profile", "long_term", "user_memory")
                if not long_term and str(rec.get("session_id")) != str(session_id or ""):
                    continue
            if rec.get("expires_at") and rec["expires_at"] < now:
                continue
            sim = float(F.cosine_similarity(q[None], rec["vector"][None], dim=-1).item())
            has_causal = any(edge.get("source_evidence_id") == eid and edge.get("status") == "candidate" for edge in self.causal_edges.values())
            score = sim * rec["confidence"] * rec["reliability"] + (0.03 if has_causal else 0.0)
            rows.append((score, eid, rec))
        rows.sort(key=lambda x: x[0], reverse=True)
        chosen = rows[:max(1, int(top_k))]
        if chosen:
            weights = torch.tensor([max(0.0, x[0]) for x in chosen], dtype=torch.float32)
            if float(weights.sum()) <= 1e-8: weights.fill_(1.0)
            weights = weights / weights.sum()
            out = sum((w * item[2]["vector"] for w, item in zip(weights, chosen)), torch.zeros(self.dim))
        else:
            out = torch.zeros(self.dim)
        tree_rows = []
        for nid, node in self.recursive_nodes.items():
            if node["scope"] not in allowed: continue
            evidence = self.evidence.get(node.get("evidence_id"), {})
            if evidence.get("status") in ("rolled_back", "refuted", "expired"): continue
            if evidence.get("expires_at") and evidence["expires_at"] < now: continue
            if node["scope"].startswith("user:") and node.get("session_id"):
                if node.get("session_id") != str(session_id or ""): continue
            sim = float(F.cosine_similarity(q[None], node["vector"][None], dim=-1).item())
            tree_rows.append((sim, nid, node))
        tree_rows.sort(key=lambda x: x[0], reverse=True)
        tree_chosen = tree_rows[:max(1, int(top_k))]
        if tree_chosen:
            tw = torch.softmax(torch.tensor([x[0] for x in tree_chosen], dtype=torch.float32), dim=0)
            tree_vec = sum((w * item[2]["vector"] for w, item in zip(tw, tree_chosen)), torch.zeros(self.dim))
            out = 0.75 * out + 0.25 * tree_vec
        if device is not None:
            out = out.to(device)
        hits = [{"evidence_id": eid, "object_id": r["object_id"], "stage_id": r["stage_id"],
                 "score": float(score), "status": r["status"], "source": r["source"]}
                for score, eid, r in chosen]
        hits.extend({"recursive_node_id": nid, "evidence_id": n["evidence_id"],
                     "object_id": n["object_id"], "stage_id": n["stage_id"],
                     "level": n["level"], "score": float(score)}
                    for score, nid, n in tree_chosen)
        return out, hits

    def review(self, evidence_id, *, confirmed=True, confidence_delta=0.05):
        rec = self.evidence.get(evidence_id)
        if not rec: return False
        rec["review_count"] += 1
        rec["last_reviewed"] = datetime.now(timezone.utc).isoformat()
        rec["confidence"] = max(0.0, min(1.0, rec["confidence"] + (confidence_delta if confirmed else -abs(confidence_delta))))
        if confirmed and rec["status"] == "conflicted":
            rec["status"] = "needs_arbitration"
        key = (rec["scope"], rec["object_id"])
        for stage in self.objects.get(key, []):
            if evidence_id in stage.get("evidence_ids", []): stage["数"]["confidence"] = rec["confidence"]
        self.audit_log.append({"action": "review", "evidence_id": evidence_id, "confirmed": bool(confirmed)})
        self.audit_log = self.audit_log[-10000:]
        return True

    def arbitrate(self, evidence_id, decision):
        if decision not in ("support", "refute", "retain_both"):
            raise ValueError("decision must be support/refute/retain_both")
        rec = self.evidence.get(evidence_id)
        if not rec: return False
        rec["status"] = {"support": "active", "refute": "refuted", "retain_both": "conflicted"}[decision]
        key = (rec["scope"], rec["object_id"])
        for stage in self.objects.get(key, []):
            if evidence_id in stage.get("evidence_ids", []):
                stage["理"]["status"] = rec["status"]
        self.audit_log.append({"action": "arbitrate", "evidence_id": evidence_id, "decision": decision})
        self.audit_log = self.audit_log[-10000:]
        return True

    def expire(self, now_ts=None):
        now_ts = datetime.now(timezone.utc).timestamp() if now_ts is None else float(now_ts)
        expired = []
        for eid, rec in self.evidence.items():
            if rec.get("expires_at") and rec["expires_at"] < now_ts and rec["status"] not in ("expired", "rolled_back"):
                rec["status"] = "expired"; expired.append(eid)
                key = (rec["scope"], rec["object_id"])
                for stage in self.objects.get(key, []):
                    if eid in stage.get("evidence_ids", []):
                        stage["status"] = "expired"; stage["理"]["status"] = "expired"
        if expired:
            self.audit_log.append({"action": "expire", "evidence_ids": expired})
            self.audit_log = self.audit_log[-10000:]
        return expired

    def rollback(self, evidence_id):
        rec = self.evidence.get(evidence_id)
        if not rec: return False
        rec["status"] = "rolled_back"
        key = (rec["scope"], rec["object_id"])
        for stage in self.objects.get(key, []):
            if evidence_id in stage.get("evidence_ids", []):
                stage["status"] = "rolled_back"
                stage["理"]["status"] = "rolled_back"
        for node in self.concepts.values():
            if evidence_id in node.get("evidence_ids", []): node["evidence_ids"].remove(evidence_id)
        for edge_id in [k for k,v in self.causal_edges.items() if v.get("source_evidence_id") == evidence_id]:
            self.causal_edges.pop(edge_id, None)
        for node_id in [k for k,v in self.recursive_nodes.items() if v.get("evidence_id") == evidence_id]:
            self.recursive_nodes.pop(node_id, None)
        for skey in list(self.sessions):
            self.sessions[skey] = [x for x in self.sessions[skey] if x != evidence_id]
        self.audit_log.append({"action": "rollback", "evidence_id": evidence_id})
        self.audit_log = self.audit_log[-10000:]
        return True

    def export_state(self):
        return {"version": 1, "dim": self.dim, "max_evidence": self.max_evidence,
                "max_recursive_nodes": self.max_recursive_nodes,
                "objects": self.objects, "evidence": self.evidence,
                "concepts": self.concepts, "causal_edges": self.causal_edges,
                "recursive_nodes": self.recursive_nodes, "sessions": self.sessions,
                "snapshots": self.snapshots, "audit_log": self.audit_log[-10000:],
                "causal_models": self.causal_models, "causal_experiments": self.causal_experiments}

    def load_state(self, state):
        if not isinstance(state, dict) or int(state.get("dim", -1)) != self.dim:
            raise ValueError("unified cognitive memory dimension/version mismatch")
        self.objects = state.get("objects", {})
        self.evidence = state.get("evidence", {})
        self.concepts = state.get("concepts", {})
        self.causal_edges = state.get("causal_edges", {})
        self.recursive_nodes = state.get("recursive_nodes", {})
        self.sessions = state.get("sessions", {})
        self.snapshots = state.get("snapshots", {})
        self.audit_log = state.get("audit_log", [])
        self.causal_models = state.get("causal_models", {})
        self.causal_experiments = state.get("causal_experiments", {})
        if len(self.evidence) > self.max_evidence or len(self.recursive_nodes) > self.max_recursive_nodes:
            raise MemoryError("loaded memory exceeds configured mobile memory limits")

    def merge_state(self, state):
        """将外部用户记忆合并进检查点模型记忆，不覆盖另一命名空间。"""
        if not isinstance(state, dict) or int(state.get("dim", -1)) != self.dim:
            raise ValueError("external memory dimension/version mismatch")
        incoming_evidence = state.get("evidence", {})
        incoming_nodes = state.get("recursive_nodes", {})
        if len(set(self.evidence) | set(incoming_evidence)) > self.max_evidence:
            raise MemoryError("merged evidence exceeds max_evidence; export/archive before merge")
        if len(set(self.recursive_nodes) | set(incoming_nodes)) > self.max_recursive_nodes:
            raise MemoryError("merged recursive nodes exceed max_recursive_nodes; export/archive before merge")
        for name in ("evidence", "concepts", "causal_edges", "recursive_nodes", "snapshots", "causal_models", "causal_experiments"):
            getattr(self, name).update(state.get(name, {}))
        for key, stages in state.get("objects", {}).items():
            target = self.objects.setdefault(key, [])
            seen = {x.get("stage_id") for x in target}
            target.extend(x for x in stages if x.get("stage_id") not in seen)
        for key, ids in state.get("sessions", {}).items():
            cur = self.sessions.setdefault(key, [])
            self.sessions[key] = (cur + [x for x in ids if x not in cur])[-128:]
        self.audit_log.extend(state.get("audit_log", []))
        self.audit_log = self.audit_log[-10000:]


def audit_dataset_quality(pairs, license_manifest=None):
    """重复/近重复/冲突问答审计；冲突答案保留为反例，不静默覆盖。"""
    import difflib
    seen, clean, flags, prior_questions = {}, [], [], []
    for q, a in pairs:
        nq, na = _norm_text(q), _norm_text(a)
        if not nq or not na:
            flags.append({"kind": "empty_pair", "question": str(q)[:120]}); continue
        if nq in seen:
            if seen[nq] == na:
                flags.append({"kind": "exact_duplicate", "question": q[:120]}); continue
            flags.append({"kind": "conflicting_answers", "question": q[:120], "old_answer": seen[nq][:120], "new_answer": na[:120]})
            clean.append((q, a)); continue
        for pq in prior_questions[-256:]:
            if abs(len(nq)-len(pq)) <= max(2, int(0.08*max(len(nq),len(pq)))):
                ratio = difflib.SequenceMatcher(None,nq,pq,autojunk=False).ratio()
                if ratio >= 0.94 and nq != pq:
                    flags.append({"kind":"near_duplicate_question","question":q[:120],"similarity":round(ratio,4)}); break
        seen[nq]=na; prior_questions.append(nq); clean.append((q,a))
    manifest=None
    if license_manifest and os.path.isfile(license_manifest):
        try:
            with open(license_manifest,"r",encoding="utf-8") as f: manifest=json.load(f)
        except Exception as e: manifest={"parse_error":str(e)}
    return clean,{"input_pairs":len(pairs),"kept_pairs":len(clean),"flags":flags[:5000],
                  "license_manifest":manifest,"license_status":"declared" if isinstance(manifest,dict) and manifest.get("license") else "unknown_requires_manual_audit"}


def run_v256_system_eval(dim=32):
    """结构级回归测试；不冒充语言能力基准。"""
    mem = UnifiedCognitiveMemory(dim)
    v1 = F.normalize(torch.randn(dim), dim=0)
    a = mem.observe(text="机器因为过热导致停机", vector=v1, user_id="u1", session_id="s1", source="test", object_id="machine-1", confidence=.8, reliability=.9, rationale="test", tree_vectors=[torch.stack([v1, v1])])
    dup = mem.observe(text="机器因为过热导致停机", vector=v1, user_id="u1", session_id="s1", source="test", object_id="machine-1")
    assert dup["duplicate"] and a["stage_id"] == dup["stage_id"]
    v2 = F.normalize(v1 + .15 * torch.randn(dim), dim=0)
    b = mem.observe(text="机器没有过热", vector=v2, user_id="u1", session_id="s1", source="test2", object_id="machine-1", tree_vectors=[torch.stack([v2])])
    assert b["stage_id"] != a["stage_id"] and b["conflicts_with"]
    out, hits = mem.retrieve(vector=v1, user_id="u1", session_id="s1")
    assert out.shape[0] == dim and hits and mem.recursive_nodes
    _, isolated = mem.retrieve(vector=v1, user_id="u2", session_id="s1")
    assert not isolated
    _, cross_session = mem.retrieve(vector=v1, user_id="u1", session_id="s2")
    assert not cross_session
    assert any(e["source_evidence_id"] == a["evidence_id"] for e in mem.causal_edges.values())
    assert mem.rollback(b["evidence_id"])
    assert mem.objects[("user:u1", "machine-1")][-1]["stage_id"] == b["stage_id"]
    assert mem.objects[("user:u1", "machine-1")][-1]["status"] == "rolled_back"
    # ACT 节点停止与梯度回传
    rec = SegmentRecurrence(dim, segment_size=4, tree_levels=3, max_depth=3, compute_budget_nodes=3)
    xx = torch.randn(2, 12, dim, requires_grad=True)
    yy, rs = rec(xx); (yy.square().mean() + rs["depth_penalty"] + rs["consist_loss"]).backward()
    assert rec.stop_head[-1].weight.grad is not None
    # 三语言路由和标签长度一致
    lang_rows = [("中文测试",0),("学而时习之，不亦说乎",1),("This is a test.",2),("これは日本語です。",3)]
    for txt, expected in lang_rows:
        assert detect_language(txt) == expected
        tags = text_to_three_tags(txt); assert len(tags[0]) == len(tags[1]) == len(txt)
    # 冲突答案保留为反例
    kept, qr = audit_dataset_quality([("同一问题","答案甲"),("同一问题","答案乙")])
    assert len(kept) == 2 and any(x["kind"] == "conflicting_answers" for x in qr["flags"])
    return {"object_stage_evolution": "pass", "duplicate_idempotency": "pass",
            "conflict_tracking": "pass", "retrieval": "pass", "user_isolation": "pass",
            "session_isolation": "pass", "causal_candidate_provenance": "pass",
            "rollback": "pass", "node_act_gradient": "pass",
            "multilingual_script_routing": "pass; Stanza parser is optional via --use-stanza-tags (requires models)",
            "conflicting_answer_retention": "pass",
            "causal_discovery_quality": "V25.7 KRR-HSIC pairwise ANM candidate; not ground truth",
            "full_semantic_causal_reasoning": "SCM do/CF/adjustment implemented under explicit DAG and assumptions; no guarantee under unmeasured confounding"}



def run_v256_stress_eval(dim=64, items=1000):
    """CPU 内存账本压力测试；只测结构吞吐，不替代 Android 实机压力测试。"""
    import time, resource
    mem=UnifiedCognitiveMemory(dim)
    t0=time.time()
    for i in range(items):
        vec=torch.randn(dim)
        mem.observe(text=f"synthetic evidence {i} because event {i} caused result {i+1}",
                    vector=vec,user_id="stress",session_id=f"s{i%4}",source="stress",
                    object_id=f"object-{i%100}",confidence=.5,reliability=.5)
    elapsed=time.time()-t0
    q=torch.randn(dim)
    t1=time.time()
    for sid in ("s0","s1","s2","s3"):
        mem.retrieve(vector=q,user_id="stress",session_id=sid,top_k=8)
    retrieval_s=time.time()-t1
    state=mem.export_state(); restored=UnifiedCognitiveMemory(dim); restored.load_state(state)
    rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {"items":items,"objects":len(mem.objects),"evidence":len(mem.evidence),
            "causal_candidates":len(mem.causal_edges),"write_seconds":round(elapsed,3),
            "four_session_retrieval_seconds":round(retrieval_s,3),
            "checkpoint_roundtrip":"pass" if len(restored.evidence)==items else "fail",
            "process_maxrss_kb":int(rss_kb),"device":"cpu",
            "android_device_validation":"not_run_here"}


# ============================================================
# V25.7: SCM 因果推断 / 概念树治理 / Stanza 形态句法解析
# ============================================================
V25_ARCH_VERSION = 7

class StructuralCausalModel:
    """线性结构因果模型（SCM）。估计依赖显式 DAG 与可观测变量；不自动解决未测量混杂。"""
    def __init__(self, variables, parents=None, ridge=1e-6):
        self.variables = list(variables)
        if len(set(self.variables)) != len(self.variables) or not self.variables:
            raise ValueError("variables 必须是非空且不重复的变量名列表")
        self.parents = {v: list((parents or {}).get(v, [])) for v in self.variables}
        self.ridge = float(ridge)
        self.models = {}
        self.residual_cov = {}
        self.n = 0
        self.fitted = False
        self._validate_dag()

    def _validate_dag(self):
        for child, ps in self.parents.items():
            if child in ps or any(p not in self.variables for p in ps):
                raise ValueError(f"非法父节点定义: {child} <- {ps}")
        indeg = {v: len(self.parents[v]) for v in self.variables}
        children = {v: [] for v in self.variables}
        for c, ps in self.parents.items():
            for p in ps: children[p].append(c)
        q = [v for v in self.variables if indeg[v] == 0]; order=[]
        while q:
            v=q.pop(0); order.append(v)
            for c in children[v]:
                indeg[c]-=1
                if indeg[c]==0: q.append(c)
        if len(order) != len(self.variables): raise ValueError("因果图存在有向环，SCM 必须是 DAG")
        self.order = order

    def fit(self, data):
        import numpy as np
        if hasattr(data, "to_dict"):
            data = {k: np.asarray(v, dtype=float) for k,v in data.to_dict(orient="list").items()}
        X = {v: np.asarray(data[v], dtype=float).reshape(-1) for v in self.variables}
        n = len(X[self.variables[0]])
        if n < 5 or any(len(x)!=n for x in X.values()): raise ValueError("每个变量至少需要 5 条且长度一致的数据")
        if any(not np.isfinite(x).all() for x in X.values()): raise ValueError("数据包含 NaN/Inf，请先处理缺失值")
        self.models = {}
        for v in self.order:
            ps = self.parents[v]
            A = np.column_stack([np.ones(n)] + [X[p] for p in ps])
            gram = A.T @ A + self.ridge * np.eye(A.shape[1])
            gram[0,0] -= self.ridge
            beta = np.linalg.solve(gram, A.T @ X[v])
            resid = X[v] - A @ beta
            self.models[v] = {"intercept":float(beta[0]), "coefficients":{p:float(b) for p,b in zip(ps,beta[1:])},
                              "residual_std":float(resid.std(ddof=min(1,n-1))), "n":n}
        self.n=n; self.fitted=True
        return self

    def _predict_one(self, v, values, noise=None):
        m=self.models[v]
        return m["intercept"] + sum(b*values[p] for p,b in m["coefficients"].items()) + (0.0 if noise is None else noise.get(v,0.0))

    def predict(self, exogenous=None, noise=None):
        if not self.fitted: raise RuntimeError("SCM 尚未 fit")
        vals=dict(exogenous or {})
        for v in self.order:
            if v not in vals: vals[v]=self._predict_one(v,vals,noise)
        return vals

    def intervene(self, intervention, exogenous=None):
        """do(X=x): 固定干预节点方程，其余变量按 DAG 重新传播。"""
        if not intervention: raise ValueError("intervention 不能为空")
        unknown=set(intervention)-set(self.variables)
        if unknown: raise ValueError(f"未知干预变量: {sorted(unknown)}")
        vals=dict(exogenous or {}); vals.update({k:float(v) for k,v in intervention.items()})
        for v in self.order:
            if v not in intervention and v not in vals: vals[v]=self._predict_one(v,vals)
        return {"intervention":dict(intervention),"values":vals,"method":"linear_SCM_do_operator",
                "assumptions":["DAG 正确","结构方程线性且加性","变量测量充分","无未测量混杂或已在 DAG 中表示"]}

    def counterfactual(self, factual, intervention):
        """Abduction-Action-Prediction：由事实反推残差，替换干预方程，再传播。"""
        if not self.fitted: raise RuntimeError("SCM 尚未 fit")
        if set(factual) != set(self.variables): raise ValueError("factual 必须为所有模型变量提供观测值")
        noise={}
        for v in self.order:
            m=self.models[v]
            base=m["intercept"]+sum(b*float(factual[p]) for p,b in m["coefficients"].items())
            noise[v]=float(factual[v])-base
        vals={}
        for v in self.order:
            if v in intervention: vals[v]=float(intervention[v])
            else: vals[v]=self._predict_one(v,vals,noise)
        return {"factual":{k:float(v) for k,v in factual.items()},"intervention":dict(intervention),
                "counterfactual":vals,"abducted_noise":noise,"method":"abduction_action_prediction",
                "assumptions":["个体结构方程不变","线性加性 SCM","残差可解释为个体外生噪声","无未建模混杂"]}

    def adjusted_effect(self, data, treatment, outcome, confounders):
        """线性回归调整估计 ATE/单位处理效应；confounders 必须由设计/领域知识指定。"""
        import numpy as np
        if treatment not in self.variables or outcome not in self.variables: raise ValueError("treatment/outcome 不在变量列表")
        cs=list(confounders or [])
        if treatment in cs or outcome in cs or any(c not in self.variables for c in cs): raise ValueError("confounders 定义无效")
        y=np.asarray(data[outcome],float); t=np.asarray(data[treatment],float)
        A=np.column_stack([np.ones(len(y)),t]+[np.asarray(data[c],float) for c in cs])
        beta=np.linalg.lstsq(A,y,rcond=None)[0]
        resid=y-A@beta; dof=max(1,len(y)-A.shape[1]); sigma2=float((resid@resid)/dof)
        cov=sigma2*np.linalg.pinv(A.T@A); se=float(np.sqrt(max(0,cov[1,1])))
        return {"treatment":treatment,"outcome":outcome,"adjusted_effect":float(beta[1]),
                "standard_error":se,"ci95":[float(beta[1]-1.96*se),float(beta[1]+1.96*se)],
                "adjusted_for":cs,"n":len(y),"method":"OLS_covariate_adjustment",
                "warning":"仅当指定协变量足以阻断后门路径、无重要未测量混杂、模型形式合理时才有因果解释；否则仅为调整关联。"}

    def randomized_intervention_effect(self, data, treatment, outcome, treated_value=1.0, control_value=0.0, bootstrap=500, seed=7):
        """对真实随机分配/近似随机分配的干预组估计均值差与 bootstrap CI。"""
        import numpy as np
        t=np.asarray(data[treatment],float); y=np.asarray(data[outcome],float)
        a=y[np.isclose(t,float(treated_value))]; b=y[np.isclose(t,float(control_value))]
        if len(a)<5 or len(b)<5: raise ValueError("干预组与对照组都至少需要 5 个样本")
        effect=float(a.mean()-b.mean()); rng=np.random.default_rng(seed); boots=[]
        for _ in range(max(100,int(bootstrap))):
            boots.append(float(rng.choice(a,len(a),replace=True).mean()-rng.choice(b,len(b),replace=True).mean()))
        lo,hi=np.quantile(boots,[0.025,0.975])
        return {"treatment":treatment,"outcome":outcome,"treated_value":float(treated_value),"control_value":float(control_value),
                "effect":effect,"ci95":[float(lo),float(hi)],"n_treated":len(a),"n_control":len(b),
                "method":"randomized_group_difference_bootstrap",
                "warning":"只有在处理分配随机或可交换性成立时才可解释为因果效应。"}

    def export_state(self):
        return {"variables":self.variables,"parents":self.parents,"ridge":self.ridge,"models":self.models,"n":self.n,"fitted":self.fitted}

    @classmethod
    def from_state(cls, state):
        obj=cls(state["variables"],state["parents"],state.get("ridge",1e-6)); obj.models=state.get("models",{}); obj.n=int(state.get("n",0)); obj.fitted=bool(state.get("fitted",False)); return obj


def learn_pairwise_causal_direction(data, variables=None, confounders=None, max_samples=500):
    """非线性加性噪声模型（KRR + HSIC）方向评分；控制已测协变量后做两两方向候选。"""
    import numpy as np
    names=list(variables or data.keys()); results=[]
    def kernel(A):
        A=np.asarray(A,float).reshape(len(A),-1)
        d2=np.maximum(0.0,(A*A).sum(1)[:,None]+(A*A).sum(1)[None,:]-2*A@A.T)
        nz=d2[d2>1e-12]; scale=float(np.median(nz)) if nz.size else 1.0
        return np.exp(-d2/(2.0*max(scale,1e-8)))
    def hsic(K,L):
        n=len(K); H=np.eye(n)-np.ones((n,n))/n
        return float(np.sum((H@K@H)*(H@L@H))/max((n-1)**2,1))
    def residualize(v,C):
        if C is None or C.shape[1]==0: return v-v.mean()
        K=kernel(C); alpha=np.linalg.solve(K+1e-3*np.eye(len(v)),v-v.mean())
        return (v-v.mean())-K@alpha
    def anm_score(src,dst):
        K=kernel(src); alpha=np.linalg.solve(K+1e-3*np.eye(len(src)),dst-dst.mean())
        resid=(dst-dst.mean())-K@alpha
        return hsic(K,kernel(resid)),float(np.mean(resid**2))
    for i,a in enumerate(names):
        for b in names[i+1:]:
            x=np.asarray(data[a],float).reshape(-1); y=np.asarray(data[b],float).reshape(-1)
            if len(x)!=len(y) or len(x)<30: continue
            cs=[c for c in (confounders or []) if c not in (a,b) and c in data]
            if len(x)>max_samples:
                ix=np.linspace(0,len(x)-1,max_samples).astype(int); x=x[ix]; y=y[ix]
                C=np.column_stack([np.asarray(data[c],float).reshape(-1)[ix] for c in cs]) if cs else None
            else: C=np.column_stack([np.asarray(data[c],float).reshape(-1) for c in cs]) if cs else None
            xr=residualize(x,C); yr=residualize(y,C)
            ab,ab_var=anm_score(xr,yr); ba,ba_var=anm_score(yr,xr)
            margin=abs(ab-ba)/(ab+ba+1e-12)
            preferred=a+"->"+b if ab<ba else b+"->"+a
            results.append({"x":a,"y":b,"score_x_to_y":ab,"score_y_to_x":ba,
                            "preferred_direction":preferred,"direction_margin":margin,
                            "status":"weak_candidate" if margin<0.03 else "ANM_candidate",
                            "adjusted_for_observed_covariates":cs,"samples_used":len(x),
                            "warning":"KRR-HSIC 两两 ANM 候选；控制仅覆盖已提供协变量，未测混杂、选择偏差及模型失配仍可能使方向错误。需随机干预/领域知识验证。"})
    return results


def learn_acyclic_causal_skeleton(direction_rows, variables, min_margin=0.03):
    """将高方向差异的两两候选按置信差排序，贪心加入并拒绝成环边；输出候选 DAG 而非真因果图。"""
    parents={v:[] for v in variables}; accepted=[]; rejected=[]
    def has_path(start,target):
        stack=[start]; seen=set()
        while stack:
            cur=stack.pop()
            if cur==target: return True
            if cur in seen: continue
            seen.add(cur)
            for child,ps in parents.items():
                if cur in ps: stack.append(child)
        return False
    rows=sorted([r for r in direction_rows if r["direction_margin"]>=min_margin],key=lambda r:r["direction_margin"],reverse=True)
    for r in rows:
        src,dst=r["preferred_direction"].split("->",1)
        if has_path(dst,src): rejected.append({"edge":src+"->"+dst,"reason":"would_create_cycle"}); continue
        parents[dst].append(src); accepted.append({"source":src,"target":dst,"direction_margin":r["direction_margin"],"status":"candidate"})
    return {"parents":parents,"candidate_edges":accepted,"rejected_cycles":rejected,
            "status":"candidate_DAG_not_causally_identified","warning":"边方向来自观察数据 ANM 评分，必须用实验/领域约束验证；该步骤不消除未测混杂。"}


class GovernedConceptTree:
    """带稳定概念 ID 的在线概念树治理器：分裂、合并、重挂接、快照与审计。"""
    def __init__(self, dim, split_min=12, split_similarity=0.55, merge_similarity=0.94, assignment_threshold=0.45):
        self.dim=int(dim); self.split_min=int(split_min); self.split_similarity=float(split_similarity); self.merge_similarity=float(merge_similarity); self.assignment_threshold=float(assignment_threshold)
        self.nodes={}; self.audit=[]; self.version=0

    @staticmethod
    def _cid(seed): return _stable_id("ct",seed)

    def add(self, vector, evidence_id, label="concept", parent_id=None, concept_id=None):
        v=F.normalize(torch.as_tensor(vector,dtype=torch.float32).reshape(-1),dim=0).cpu()
        if v.numel()!=self.dim: raise ValueError("concept vector dimension mismatch")
        best=None; sim=-1
        for cid,n in self.nodes.items():
            if n.get("status")=="active":
                s=float(F.cosine_similarity(v[None],n["prototype"][None]).item())
                if s>sim: best,sim=cid,s
        if best is None or sim<self.assignment_threshold:
            cid=str(concept_id or self._cid(str(evidence_id))); self.nodes[cid]={"concept_id":cid,"label":str(label),"prototype":v,"evidence_ids":[str(evidence_id)],"members":[v],"parent_id":parent_id,"children":[],"status":"active","created_version":self.version}
            if parent_id in self.nodes: self.nodes[parent_id]["children"].append(cid)
            self.version+=1; return cid,"created"
        n=self.nodes[best]; n["members"].append(v); n["evidence_ids"].append(str(evidence_id)); n["prototype"]=F.normalize(torch.stack(n["members"]).mean(0),dim=0)
        return best,"assigned"

    def _reparent(self, child, parent):
        if child==parent: return False
        cur=parent; seen={child}
        while cur:
            if cur in seen: return False
            seen.add(cur); cur=self.nodes.get(cur,{}).get("parent_id")
        old=self.nodes[child].get("parent_id")
        if old in self.nodes and child in self.nodes[old]["children"]: self.nodes[old]["children"].remove(child)
        self.nodes[child]["parent_id"]=parent
        if parent in self.nodes and child not in self.nodes[parent]["children"]: self.nodes[parent]["children"].append(child)
        return True

    def maintain(self):
        changes=[]; active=[(cid,n) for cid,n in self.nodes.items() if n.get("status")=="active"]
        # split: two-means on members; only commit when both clusters are substantial and separated
        for cid,n in list(active):
            m=n.get("members",[])
            if len(m)<self.split_min: continue
            mat=F.normalize(torch.stack(m),dim=-1)
            pair_sim=mat @ mat.T
            pair_sim.fill_diagonal_(1.0)
            flat=int(torch.argmin(pair_sim).item()); i0=flat // len(m); i1=flat % len(m)
            c0=mat[i0].clone(); c1=mat[i1].clone()
            mask=torch.zeros(len(m),dtype=torch.bool)
            for _ in range(12):
                d0=1-(mat@c0); d1=1-(mat@c1); new_mask=d1<d0
                if int(new_mask.sum())<3 or int((~new_mask).sum())<3: break
                mask=new_mask
                nc0=F.normalize(mat[~mask].mean(0),dim=0); nc1=F.normalize(mat[mask].mean(0),dim=0)
                if torch.allclose(c0,nc0,atol=1e-4) and torch.allclose(c1,nc1,atol=1e-4): break
                c0,c1=nc0,nc1
            if int(mask.sum())>=3 and int((~mask).sum())>=3 and float(F.cosine_similarity(c0[None],c1[None]))<self.split_similarity:
                new_id=self._cid(cid+":split:"+str(self.version)); old_e=n["evidence_ids"]
                ids0=[old_e[k] for k in range(len(old_e)) if not bool(mask[k])]; ids1=[old_e[k] for k in range(len(old_e)) if bool(mask[k])]
                n["members"]=[x for k,x in enumerate(m) if not bool(mask[k])]; n["evidence_ids"]=ids0; n["prototype"]=F.normalize(torch.stack(n["members"]).mean(0),dim=0)
                self.nodes[new_id]={"concept_id":new_id,"label":n["label"]+"/分支","prototype":F.normalize(torch.stack([x for k,x in enumerate(m) if bool(mask[k])]).mean(0),dim=0),"members":[x for k,x in enumerate(m) if bool(mask[k])],"evidence_ids":ids1,"parent_id":n.get("parent_id"),"children":[],"status":"active","created_version":self.version}
                if n.get("parent_id") in self.nodes: self.nodes[n["parent_id"]]["children"].append(new_id)
                changes.append({"action":"split","from":cid,"to":new_id,"moved_evidence":len(ids1)})
        # merge near-duplicate active concepts; retain survivor ID and redirect loser
        active=[(cid,n) for cid,n in self.nodes.items() if n.get("status")=="active"]
        merged=set()
        for i,(a,na) in enumerate(active):
            if a in merged: continue
            for b,nb in active[i+1:]:
                if b in merged or na.get("status")!="active" or nb.get("status")!="active": continue
                sim=float(F.cosine_similarity(na["prototype"][None],nb["prototype"][None]))
                if sim>=self.merge_similarity:
                    na["members"].extend(nb.get("members",[])); na["evidence_ids"]=list(dict.fromkeys(na["evidence_ids"]+nb.get("evidence_ids",[])))
                    na["prototype"]=F.normalize(torch.stack(na["members"]).mean(0),dim=0)
                    for ch in list(nb.get("children",[])): self._reparent(ch,a)
                    nb["status"]="merged"; nb["redirect_to"]=a
                    if nb.get("parent_id") in self.nodes and b in self.nodes[nb["parent_id"]]["children"]: self.nodes[nb["parent_id"]]["children"].remove(b)
                    merged.add(b); changes.append({"action":"merge","from":b,"to":a,"similarity":sim})
        # hierarchy reorganization: attach each active node to closest strictly broader prototype only if similarity supports it
        active=[(cid,n) for cid,n in self.nodes.items() if n.get("status")=="active"]
        for cid,n in active:
            candidates=[]
            for pid,pn in active:
                if pid==cid or len(pn.get("members",[]))<=len(n.get("members",[])): continue
                s=float(F.cosine_similarity(n["prototype"][None],pn["prototype"][None]))
                if s>=0.80: candidates.append((s,pid))
            if candidates:
                _,pid=max(candidates)
                if n.get("parent_id")!=pid and self._reparent(cid,pid): changes.append({"action":"reparent","node":cid,"parent":pid})
        if changes:
            self.version+=1; self.audit.append({"version":self.version,"changes":changes}); self.audit=self.audit[-1000:]
        return changes

    def export_state(self): return {"dim":self.dim,"nodes":self.nodes,"audit":self.audit,"version":self.version}
    def load_state(self,s):
        if int(s.get("dim",-1))!=self.dim: raise ValueError("concept tree dimension mismatch")
        self.nodes=s.get("nodes",{}); self.audit=s.get("audit",[]); self.version=int(s.get("version",0))


_STANZA_PIPELINE_CACHE = {}

def stanza_parse(text, lang, model_dir=None):
    """Stanza 正式形态句法解析；没有模型时明确失败，不回退伪装成成熟解析。"""
    try: import stanza
    except ImportError as e: raise RuntimeError("缺少 stanza。安装：pip install stanza") from e
    langmap={"zh":"zh-hans","zh-hans":"zh-hans","en":"en","ja":"ja"}
    if lang not in langmap: raise ValueError("lang 仅支持 zh/en/ja")
    kwargs={"lang":langmap[lang],"processors":"tokenize,pos,lemma,depparse","use_gpu":False,"verbose":False}
    if model_dir: kwargs["dir"]=model_dir
    cache_key=(langmap[lang],model_dir or "")
    try:
        pipe=_STANZA_PIPELINE_CACHE.get(cache_key)
        if pipe is None:
            pipe=stanza.Pipeline(**kwargs); _STANZA_PIPELINE_CACHE[cache_key]=pipe
    except Exception as e: raise RuntimeError(f"Stanza 模型未安装或加载失败。先运行 stanza.download('{langmap[lang]}')；原始错误：{e}")
    doc=pipe(text); rows=[]
    for sent in doc.sentences:
        for w in sent.words:
            rows.append({"text":w.text,"lemma":w.lemma,"upos":w.upos,"xpos":w.xpos,"features":w.feats,
                         "head":int(w.head),"deprel":w.deprel,"start_char":getattr(w,"start_char",None),"end_char":getattr(w,"end_char",None)})
    return {"lang":lang,"parser":"Stanza","sentences":len(doc.sentences),"tokens":rows}


def _ucm_register_causal_model(self, model_id, scm, *, evidence_ids=None, scope="model", assumptions=None):
    if not getattr(scm, "fitted", False): raise ValueError("只能登记已拟合 SCM")
    refs=[e for e in (evidence_ids or []) if e in self.evidence]
    rec={"model_id":str(model_id),"scope":str(scope),"scm":scm.export_state(),"evidence_ids":refs,
         "assumptions":list(assumptions or ["DAG 与结构方程需独立验证"]),"created_at":datetime.now(timezone.utc).isoformat(),"status":"estimated"}
    self.causal_models[str(model_id)]=rec
    self.audit_log.append({"action":"register_causal_model","model_id":str(model_id),"evidence_ids":refs})
    return rec


def _ucm_record_causal_experiment(self, model_id, kind, result, *, evidence_ids=None, user_id="__model__", session_id=""):
    if model_id not in self.causal_models: raise KeyError("unknown causal model_id")
    eid=_stable_id("causal_exp",model_id,kind,json.dumps(result,sort_keys=True,default=str),user_id,session_id)
    self.causal_experiments[eid]={"experiment_id":eid,"model_id":model_id,"kind":str(kind),"result":result,
        "evidence_ids":[x for x in (evidence_ids or []) if x in self.evidence],"user_id":str(user_id),"session_id":str(session_id),
        "created_at":datetime.now(timezone.utc).isoformat(),"status":"model_based_estimate"}
    self.audit_log.append({"action":"causal_experiment","experiment_id":eid,"model_id":model_id})
    return eid


def _ucm_maintain_concepts(self, *, scope=None, split_min=12, merge_similarity=0.94):
    """以 canonical evidence vectors 治理概念树，先按既有 concept_id 分组，再回写拆分/合并结果。"""
    tree=GovernedConceptTree(self.dim,split_min=split_min,merge_similarity=merge_similarity,
                             assignment_threshold=max(0.25,min(0.85,self.concept_threshold)))
    groups={}
    for eid,rec in self.evidence.items():
        if rec.get("status") in ("rolled_back","refuted","expired"): continue
        if scope is not None and rec.get("scope")!=scope: continue
        cid=rec.get("concept_id") or _stable_id("concept",rec.get("scope"),eid)
        groups.setdefault(cid,[]).append((eid,rec))
    for cid,items in groups.items():
        members=[F.normalize(rec["vector"].detach().float().cpu(),dim=0) for _,rec in items]
        old=self.concepts.get(cid,{})
        tree.nodes[cid]={"concept_id":cid,"label":old.get("label","concept"),"prototype":F.normalize(torch.stack(members).mean(0),dim=0),
                         "evidence_ids":[eid for eid,_ in items],"members":members,"parent_id":old.get("parent"),
                         "children":list(old.get("children",[])),"status":"active","created_version":tree.version}
    # 继承旧树的父子引用，后续 _reparent 会检查并防止环。
    for cid,node in tree.nodes.items():
        parent=node.get("parent_id")
        if parent in tree.nodes and cid not in tree.nodes[parent]["children"]: tree.nodes[parent]["children"].append(cid)
    changes=tree.maintain()
    active={}; redirects={}
    for cid,node in tree.nodes.items():
        if node.get("status")=="active":
            active[cid]={"scope":scope or "mixed","prototype":node["prototype"].clone(),"evidence_ids":list(node["evidence_ids"]),
                         "parent":node.get("parent_id"),"count":len(node.get("evidence_ids",[])),"status":"active","children":list(node.get("children",[]))}
        elif node.get("redirect_to"): redirects[cid]=node["redirect_to"]
    for old,new_id in redirects.items():
        if old in self.concepts: self.concepts[old]["status"]="merged"; self.concepts[old]["redirect_to"]=new_id
    self.concepts.update(active)
    for cid,node in active.items():
        for eid in node["evidence_ids"]:
            rec=self.evidence.get(eid)
            if rec:
                rec["concept_id"]=cid
                key=(rec["scope"],rec["object_id"])
                for stage in self.objects.get(key,[]):
                    if eid in stage.get("evidence_ids",[]): stage["concept_id"]=cid
    self.audit_log.append({"action":"concept_tree_maintain","changes":changes,"active_concepts":len(active)})
    return {"changes":changes,"active_concepts":len(active),"redirects":redirects}


UnifiedCognitiveMemory.register_causal_model = _ucm_register_causal_model
UnifiedCognitiveMemory.record_causal_experiment = _ucm_record_causal_experiment
UnifiedCognitiveMemory.maintain_concepts = _ucm_maintain_concepts


_ORIGINAL_TEXT_TO_THREE_TAGS = text_to_three_tags
_V25_USE_STANZA_TAGS = False
_V25_STANZA_DIR = None

def text_to_three_tags(text):
    """可选以 Stanza 形态句法标签替代启发式标签；默认兼容原路径。"""
    if not _V25_USE_STANZA_TAGS:
        return _ORIGINAL_TEXT_TO_THREE_TAGS(text)
    lang_id=detect_language(text)
    lang={0:"zh",1:"zh",2:"en",3:"ja"}[lang_id]
    parsed=stanza_parse(text,lang,_V25_STANZA_DIR)
    chars=list(text); pos=[POS_DEF["x"]]*len(chars); gram=[GRAM_DEF["NONE"]]*len(chars); role=[ROLE_DEF["NONE"]]*len(chars)
    upos_map={"NOUN":"n","PROPN":"n","PRON":"r","VERB":"v","AUX":"v","ADJ":"a","ADV":"d","ADP":"p","DET":"u","NUM":"m","PART":"u","CCONJ":"c","SCONJ":"c","INTJ":"x","PUNCT":"x","SYM":"x","X":"x"}
    dep_map={"nsubj":"SUBJ","nsubj:pass":"SUBJ","csubj":"SUBJ","root":"PRED","obj":"OBJ","iobj":"OBJ","dobj":"OBJ","amod":"ATTR","nmod":"ATTR","acl":"ATTR","advmod":"ADV","obl":"ADV","aux":"FUNC","mark":"FUNC","case":"FUNC","cc":"FUNC","conj":"COMP","xcomp":"COMP","ccomp":"COMP","punct":"FUNC"}
    cursor=0
    for row in parsed["tokens"]:
        word=row["text"]
        start=text.find(word,cursor)
        if start<0: start=cursor
        end=min(len(chars),start+len(word)); cursor=end
        p=POS_DEF.get(upos_map.get(row.get("upos"),"x"),POS_DEF["x"])
        d=ROLE_DEF.get(dep_map.get(row.get("deprel"),"NONE"),ROLE_DEF["NONE"])
        feats=str(row.get("features") or "")
        g=GRAM_DEF["NONE"]
        if "Tense=Past" in feats: g=GRAM_DEF["ASP_PERF"]
        elif "Aspect=Prog" in feats: g=GRAM_DEF["ASP_PROG"]
        elif "Aspect=Perf" in feats: g=GRAM_DEF["ASP_PERF"]
        elif "Polarity=Neg" in feats: g=GRAM_DEF["NEG"]
        elif row.get("deprel")=="punct": g=GRAM_DEF["NONE"]
        for j in range(start,end): pos[j]=p; role[j]=d; gram[j]=g
    return chars,pos,gram,role


def run_v257_system_eval():
    import numpy as np
    # known synthetic SCM: Z -> X -> Y and Z -> Y; tests adjustment and intervention
    rng=np.random.default_rng(17); n=3000; z=rng.normal(size=n); x=0.8*z+rng.normal(size=n); y=2.0*x+1.5*z+rng.normal(size=n)
    data={"Z":z,"X":x,"Y":y}; scm=StructuralCausalModel(["Z","X","Y"],{"Z":[],"X":["Z"],"Y":["X","Z"]}).fit(data)
    adj=scm.adjusted_effect(data,"X","Y",["Z"])
    assert abs(adj["adjusted_effect"]-2.0)<0.12, adj
    tr=rng.integers(0,2,size=n); yr=2.0*tr+rng.normal(size=n)
    rct=scm.randomized_intervention_effect({"T":tr,"Y":yr},"T","Y",1,0,bootstrap=150)
    assert abs(rct["effect"]-2.0)<0.15, rct
    do=scm.intervene({"X":1.0},exogenous={"Z":0.0}); assert abs(do["values"]["Y"]-2.0)<0.15
    cf=scm.counterfactual({"Z":0.2,"X":1.0,"Y":3.0},{"X":0.0}); assert abs(cf["counterfactual"]["X"])<1e-8
    cyc=False
    try: StructuralCausalModel(["a","b"],{"a":["b"],"b":["a"]})
    except ValueError: cyc=True
    assert cyc
    # concept governance split/merge smoke; split uses separated vector clusters
    tree=GovernedConceptTree(4,split_min=8,split_similarity=0.95,merge_similarity=0.9999,assignment_threshold=0.40)
    for i in range(16):
        v=torch.tensor([1.,0.,0.,0.]) if i<8 else torch.tensor([0.5,0.8660254,0.,0.])
        tree.add(v,f"ev{i}","test")
    changes=tree.maintain(); assert any(c["action"]=="split" for c in changes), changes
    # merge + hierarchy: near-duplicate leaf concepts merge; smaller child can be reparented
    mt=GovernedConceptTree(3,split_min=50,merge_similarity=0.985,assignment_threshold=0.995)
    for i in range(4): mt.add([1.,0.,0.],f"ma{i}","parent")
    for i in range(2): mt.add([0.99,0.141067,0.],f"mb{i}","duplicate")
    mchanges=mt.maintain()
    assert any(c["action"]=="merge" for c in mchanges), mchanges
    ht=GovernedConceptTree(3,split_min=50,merge_similarity=0.99999,assignment_threshold=0.95)
    for i in range(6): ht.add([1.,0.,0.],f"hp{i}","broad")
    for i in range(2): ht.add([0.9,0.43589,0.],f"hc{i}","narrow")
    hchanges=ht.maintain()
    assert any(c["action"]=="reparent" for c in hchanges), hchanges
    # 账本桥接：同一 evidence_id 与 concept_id 回写；SCM 与干预记录随记忆导出
    mem=UnifiedCognitiveMemory(4,concept_threshold=0.45)
    eids=[]
    for i in range(20):
        vv=torch.tensor([1.,0.,0.,0.]) if i<10 else torch.tensor([0.5,0.8660254,0.,0.])
        rr=mem.observe(text=f"concept sample {i}",vector=vv,user_id="eval",session_id="s",source="eval",object_id=f"o{i}")
        eids.append(rr["evidence_id"])
    governed=mem.maintain_concepts(split_min=8,merge_similarity=0.9999)
    assert all(mem.evidence[e]["concept_id"] in mem.concepts for e in eids)
    mem.register_causal_model("synthetic-scm",scm,evidence_ids=eids[:2])
    expid=mem.record_causal_experiment("synthetic-scm","do",do,evidence_ids=eids[:1])
    mem2=UnifiedCognitiveMemory(4); mem2.load_state(mem.export_state())
    assert expid in mem2.causal_experiments and "synthetic-scm" in mem2.causal_models
    return {"scm_intervention_do_operator":"pass","counterfactual_abduction_action_prediction":"pass",
            "confounder_adjustment":"pass (observed covariate OLS)","randomized_intervention_estimation":"pass","dag_cycle_rejection":"pass","concept_tree_split_merge_restructure":"pass (split/merge/reparent)",
            "canonical_evidence_concept_link":"pass","causal_model_and_experiment_persistence":"pass",
            "causal_direction_learning":"pairwise_ANM_score_available_requires_validation",
            "multilingual_parser":"Stanza adapter available; external models required",
            "limitations":"synthetic tests validate implementation mechanics, not real-world causal validity or parser accuracy"}


def run_causal_csv(args):
    import csv, numpy as np
    if not args.causal_data: raise ValueError("causal-eval 需要 --causal-data CSV")
    with open(args.causal_data,encoding="utf-8-sig",newline="") as f: rows=list(csv.DictReader(f))
    if not rows: raise ValueError("CSV 无数据")
    variables=list(rows[0].keys()); data={k:np.asarray([float(r[k]) for r in rows],dtype=float) for k in variables}
    if args.causal_graph:
        with open(args.causal_graph,encoding="utf-8") as f: graph=json.load(f)
        scm=StructuralCausalModel(variables,graph).fit(data)
        out={"scm":scm.export_state()}
        if args.treatment and args.outcome:
            out["adjusted_effect"]=scm.adjusted_effect(data,args.treatment,args.outcome,[x for x in args.confounders.split(",") if x])
        if args.intervention:
            k,v=args.intervention.split("=",1); out["do"]=scm.intervene({k:float(v)})
        if args.factual:
            factual=json.loads(args.factual); k,v=args.intervention.split("=",1) if args.intervention else (None,None)
            if not k: raise ValueError("反事实计算还需要 --intervention 变量=值")
            out["counterfactual"]=scm.counterfactual(factual,{k:float(v)})
    else:
        direction_rows=learn_pairwise_causal_direction(data,variables,[x for x in args.confounders.split(",") if x])
        out={"direction_candidates":direction_rows,"candidate_dag":learn_acyclic_causal_skeleton(direction_rows,variables),
             "warning":"未提供 --causal-graph；输出 KRR-HSIC 两两 ANM 候选方向与无环候选 DAG，不生成已证实因果或 do/反事实结论。"}
    print(json.dumps(out,ensure_ascii=False,indent=2,default=lambda x: x.tolist() if hasattr(x,"tolist") else str(x)))


def run_concept_json(args):
    if not args.concept_data: raise ValueError("concept-maintain 需要 --concept-data JSON")
    with open(args.concept_data,encoding="utf-8") as f: obj=json.load(f)
    tree=GovernedConceptTree(int(obj["dim"]))
    if obj.get("state"): tree.load_state(obj["state"])
    else:
        for row in obj.get("items",[]): tree.add(row["vector"],row["evidence_id"],row.get("label","concept"),row.get("parent_id"))
    changes=tree.maintain()
    out={"changes":changes,"state":tree.export_state()}
    with open(args.concept_output,"w",encoding="utf-8") as f: json.dump(out,f,ensure_ascii=False,indent=2,default=lambda x:x.tolist() if hasattr(x,"tolist") else str(x))
    print(json.dumps({"changes":changes,"output":args.concept_output,"version":tree.version},ensure_ascii=False,indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["v3", "infer", "ar-baseline", "system-eval", "stress-test", "v257-eval", "causal-eval", "concept-maintain", "nlp-parse"], default="v3")
    ap.add_argument("--base-dir", default=BASE_DIR)
    ap.add_argument("--train", default=None)
    ap.add_argument("--holdout", default=None)
    ap.add_argument("--text", default=None, help="--mode infer 时输入待推理文本")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--steps", type=int, default=int(os.environ.get("V3_STEPS", "60")))
    ap.add_argument("--stage-cycle-steps", type=int, default=None,
                    help="阶段循环总步数；续训默认沿用检查点设置（默认 300）")
    ap.add_argument("--probe-count", type=int, default=int(os.environ.get("PROBE_COUNT", "4")))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--fresh", action="store_true", help="从头随机初始化，不加载旧检查点")
    ap.add_argument("--use-relay", action="store_true",
                    help="可选启用 AR-GRU 接力头；默认保持 XiangCore 主干非自回归")
    ap.add_argument("--stateful-stream", action="store_true",
                    help="仅当训练样本按真实连续顺序排列时启用跨样本 SSM 状态；默认逐样本重置")

    ap.add_argument("--ar-ckpt", default=None)
    ap.add_argument("--ar-dim", type=int, default=256)
    ap.add_argument("--ar-layers", type=int, default=2)
    ap.add_argument("--ar-bs", type=int, default=32)
    ap.add_argument("--ar-steps", type=int, default=3000)
    ap.add_argument("--ar-lr", type=float, default=2e-3)
    ap.add_argument("--ar-eval-every", type=int, default=250)
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--gen-n", type=int, default=100)
    ap.add_argument("--topk", type=int, default=8)
    ap.add_argument("--temp", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--license-manifest", default=None)
    ap.add_argument("--user-id", default="local-user")
    ap.add_argument("--session-id", default="default-session")
    ap.add_argument("--source", default="interactive")
    ap.add_argument("--object-id", default=None)
    ap.add_argument("--memory-state", default=None)
    ap.add_argument("--memory-max-evidence", type=int, default=5000)
    ap.add_argument("--memory-max-tree-nodes", type=int, default=40000)
    ap.add_argument("--write-memory", action="store_true", help="显式允许推理后写入用户记忆；默认只读")
    ap.add_argument("--memory-action", choices=["observe","review","support","refute","retain_both","rollback","expire"], default="observe")
    ap.add_argument("--evidence-id", default=None)
    ap.add_argument("--compute-budget-nodes", type=int, default=256)
    ap.add_argument("--refine-rounds", type=int, default=3)
    ap.add_argument("--length-ratio", type=float, default=1.35)
    ap.add_argument("--confidence-threshold", type=float, default=0.18)
    ap.add_argument("--min-gen-length", type=int, default=4)
    ap.add_argument("--stress-items", type=int, default=1000)
    ap.add_argument("--stress-dim", type=int, default=64)
    ap.add_argument("--save-every", type=int, default=100, help="每 N 步原子保存恢复点")
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--seq-max", type=int, default=None)
    ap.add_argument("--num-threads", type=int, default=None)
    ap.add_argument("--causal-data", default=None, help="因果 CSV 数据")
    ap.add_argument("--causal-graph", default=None, help="JSON DAG：{变量:[父变量,...]}")
    ap.add_argument("--treatment", default=None)
    ap.add_argument("--outcome", default=None)
    ap.add_argument("--confounders", default="")
    ap.add_argument("--intervention", default=None, help="do 干预，格式变量=数值")
    ap.add_argument("--factual", default=None, help="反事实事实状态 JSON")
    ap.add_argument("--concept-data", default=None)
    ap.add_argument("--concept-output", default="v25_concept_tree_state.json")
    ap.add_argument("--lang", choices=["zh","en","ja"], default="zh")
    ap.add_argument("--stanza-dir", default=None)
    ap.add_argument("--use-stanza-tags", action="store_true", help="训练/推理时使用 Stanza 真实形态句法标签；需预装 zh-hans/en/ja 模型")
    ap.add_argument("--concept-maintain-every", type=int, default=100, help="训练中每 N 步治理统一概念树；0 关闭")
    ap.add_argument("--maintain-concepts", action="store_true", help="本次显式记忆写入后执行概念树拆分/合并/重整")
    args = ap.parse_args()
    global _V25_USE_STANZA_TAGS, _V25_STANZA_DIR
    _V25_USE_STANZA_TAGS = bool(args.use_stanza_tags)
    _V25_STANZA_DIR = args.stanza_dir

    if args.mode == "v257-eval":
        print(json.dumps(run_v257_system_eval(), ensure_ascii=False, indent=2))
    elif args.mode == "causal-eval":
        run_causal_csv(args)
    elif args.mode == "concept-maintain":
        run_concept_json(args)
    elif args.mode == "nlp-parse":
        if not args.text: raise ValueError("nlp-parse 需要 --text")
        print(json.dumps(stanza_parse(args.text,args.lang,args.stanza_dir),ensure_ascii=False,indent=2))
    elif args.mode == "system-eval":
        print(json.dumps(run_v256_system_eval(), ensure_ascii=False, indent=2))
    elif args.mode == "stress-test":
        print(json.dumps(run_v256_stress_eval(args.stress_dim, args.stress_items), ensure_ascii=False, indent=2))
    elif args.mode == "ar-baseline":
        run_ar_baseline_mode(args)
    elif args.mode == "infer":
        run_infer_mode(args)
    else:
        run_v3_mode(args)


if __name__ == "__main__":
    main()
