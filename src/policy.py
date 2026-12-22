# -*- coding: utf-8 -*-
"""告警策略引擎：事件状态机 + N-of-M 投票 + 滞回 + 跨类仲裁 + 物理门控。

解决的问题（实测依据）：
    宿舍底噪里会零星出现 1 个窗的模型尖峰（例如 machine 中位数 0.02、单窗 0.99），
    旧逻辑只按阈值+中值滤波判断，且 machine/water 之间没有任何仲裁，
    导致界面在"机器异响 / 水声漏水"之间来回跳。

策略：
    * 每个持续型事件维护一个状态机：IDLE -> CANDIDATE -> ACTIVE -> COOLDOWN
    * CANDIDATE 阶段用 N-of-M 投票（最近 N 窗至少 k 窗命中）+ 最短持续时间才确认
    * ACTIVE 阶段用滞回阈值（进入 threshold、退出 exit_threshold），连续 miss 才结束
    * 同组类别（machine/water）互斥仲裁：已确认者占位，挑战者必须连续多窗明显更高才切换
    * 物理门控：响度、谐波性、谱平坦度、瞬态比、谱通量等（规则外置 config/rules.json）

规则文件支持热加载：每次 step() 只做一次 stat，文件变了就重新读取并校验。
"""
from __future__ import annotations

import copy
import json
import sys
import threading
from collections import deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import CLASSES, ROOT  # noqa: E402

RULES_PATH = ROOT / "config" / "rules.json"

STATE_IDLE = "IDLE"
STATE_CANDIDATE = "CANDIDATE"
STATE_ACTIVE = "ACTIVE"
STATE_COOLDOWN = "COOLDOWN"

DEFAULT_CONFIG = {
    "version": 1,
    "policy": {
        "vote": {"k": 4, "n": 6},
        "exit_misses": 2,
        "switch_margin": 0.12,
        "switch_windows": 4,
        "max_candidate_seconds": 8.0,
        "silence_floor_db": -58.0,
    },
    "calibration": {
        "similarity_threshold": 0.97,
        "level_margin_db": 4.0,
        "rms_margin_db": -6.0,
        "suppress_factor": 0.15,
        "suppress_classes": ["machine", "water"],
    },
    "groups": {
        "ambient_noise": {
            "classes": ["machine", "water"],
            "switch_margin": 0.12,
            "switch_windows": 4,
            "hold_seconds": 6.0,
        }
    },
    "custom": {"relative_margin": 0.003},
    "transient_keys": ["impact", "glass", "knock"],
    "classes": {
        "cry": {"threshold": 0.80, "exit_threshold": 0.60, "min_duration": 1.5,
                "cooldown": 8.0, "level": "info", "min_rms_db": -50.0,
                "vote": {"k": 4, "n": 6}},
        "quarrel": {"threshold": 0.92, "exit_threshold": 0.70, "min_duration": 2.0,
                    "cooldown": 15.0, "level": "warning", "min_rms_db": -45.0,
                    "vote": {"k": 4, "n": 6}},
        "impact": {"threshold": 0.60, "min_duration": 0.4, "cooldown": 1.0,
                   "level": "critical", "min_transient": 15.0, "peak_gate": -45.0,
                   "min_gap": 0.25, "max_peaks": 2},
        "machine": {"threshold": 0.80, "exit_threshold": 0.62, "min_duration": 2.0,
                    "cooldown": 20.0, "level": "warning", "min_rms_db": -48.0,
                    "min_harmonicity": 0.30, "max_transient": 30.0, "max_flux": 0.40,
                    "vote": {"k": 4, "n": 6}, "group": "ambient_noise"},
        "glass": {"threshold": 0.80, "min_duration": 0.3, "cooldown": 3.0,
                  "level": "critical", "min_transient": 12.0, "peak_gate": -42.0,
                  "min_gap": 0.70, "max_peaks": 2},
        "alarm": {"threshold": 0.80, "exit_threshold": 0.62, "min_duration": 0.5,
                  "cooldown": 25.0, "level": "critical", "min_rms_db": -55.0,
                  "vote": {"k": 3, "n": 5}},
        "knock": {"threshold": 0.80, "min_duration": 0.2, "cooldown": 2.0,
                  "level": "info", "min_transient": 10.0, "peak_gate": -40.0,
                  "min_gap": 1.0, "max_peaks": 2},
        "water": {"threshold": 0.75, "exit_threshold": 0.58, "min_duration": 3.0,
                  "cooldown": 30.0, "level": "info", "min_rms_db": -52.0,
                  "max_gap": 4, "max_transient": 20.0, "min_flatness": 0.05,
                  "max_harmonicity": 0.55, "vote": {"k": 4, "n": 6},
                  "group": "ambient_noise"},
    },
}

_LOCK = threading.Lock()
_CACHE = {"mtime": None, "cfg": None}


def _deep_merge(base, override):
    """override 覆盖 base；dict 递归合并，其它类型直接替换。"""
    if isinstance(base, dict) and isinstance(override, dict):
        out = copy.deepcopy(base)
        for k, v in override.items():
            out[k] = _deep_merge(base.get(k), v) if k in base else copy.deepcopy(v)
        return out
    return copy.deepcopy(override)


def _validate(cfg):
    if not isinstance(cfg, dict):
        raise ValueError("规则配置必须是 JSON 对象")
    classes = cfg.get("classes")
    if not isinstance(classes, dict) or not classes:
        raise ValueError("规则配置缺少 classes")
    for key, rule in classes.items():
        if not isinstance(rule, dict):
            raise ValueError(f"{key} 的规则必须是对象")
        thr = rule.get("threshold")
        if not isinstance(thr, (int, float)) or not (0.0 < thr <= 1.0):
            raise ValueError(f"{key}.threshold 必须在 (0, 1] 内")
        for fld in ("min_duration", "cooldown"):
            v = rule.get(fld, 0)
            if not isinstance(v, (int, float)) or v < 0:
                raise ValueError(f"{key}.{fld} 必须是非负数")
        if rule.get("level") not in ("info", "warning", "critical"):
            raise ValueError(f"{key}.level 必须是 info/warning/critical")
        vote = rule.get("vote")
        if vote is not None:
            k, n = vote.get("k"), vote.get("n")
            if not isinstance(k, int) or not isinstance(n, int) or k < 1 or n < k:
                raise ValueError(f"{key}.vote 需要满足 1 <= k <= n")
        ex = rule.get("exit_threshold")
        if ex is not None and not (0.0 <= ex <= 1.0):
            raise ValueError(f"{key}.exit_threshold 必须在 [0, 1] 内")
    groups = cfg.get("groups") or {}
    for gname, g in groups.items():
        if not isinstance(g, dict) or not isinstance(g.get("classes"), list):
            raise ValueError(f"groups.{gname} 缺少 classes 列表")
        for k in g["classes"]:
            if k not in classes:
                raise ValueError(f"groups.{gname} 引用了不存在的类别 {k}")
    return cfg


def load_config(force=False):
    """读取并校验规则配置；返回 (cfg, mtime)。文件变更时自动重载。"""
    try:
        mtime = RULES_PATH.stat().st_mtime_ns if RULES_PATH.exists() else None
    except OSError:
        mtime = None
    with _LOCK:
        if not force and _CACHE["cfg"] is not None and _CACHE["mtime"] == mtime:
            return _CACHE["cfg"], mtime
        raw = {}
        if RULES_PATH.exists():
            try:
                raw = json.loads(RULES_PATH.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                print(f"[策略] 规则文件 JSON 解析失败（沿用内置默认）：{exc}")
                raw = {}
        cfg = _deep_merge(DEFAULT_CONFIG, raw) if raw else copy.deepcopy(DEFAULT_CONFIG)
        try:
            _validate(cfg)
        except ValueError as exc:
            print(f"[策略] 规则校验失败（沿用内置默认）：{exc}")
            cfg = copy.deepcopy(DEFAULT_CONFIG)
        _CACHE["cfg"], _CACHE["mtime"] = cfg, mtime
        return cfg, mtime


def reload_rules():
    cfg, mtime = load_config(force=True)
    return cfg, mtime


def class_rules():
    cfg, _ = load_config()
    return cfg["classes"]


def _custom_rules():
    try:
        import custom_classes
        return custom_classes.rules()
    except Exception:
        return {}


def rule_for(key):
    """内置类别查 config/rules.json，自定义类别查注册表，否则返回默认自定义规则。"""
    cfg, _ = load_config()
    if key in cfg["classes"]:
        return cfg["classes"][key]
    custom = _custom_rules().get(key)
    if custom:
        out = dict(custom)
        out.setdefault("exit_threshold", max(0.0, out.get("threshold", 0.7) * 0.8))
        out.setdefault("vote", {"k": 3, "n": 5})
        return out
    return {"threshold": 0.70, "exit_threshold": 0.56, "min_duration": 1.0,
            "cooldown": 10.0, "level": "info", "label": key, "color": "#64748b",
            "vote": {"k": 3, "n": 5}}


def label_for(key):
    if key in CLASSES:
        return CLASSES[key]
    return (_custom_rules().get(key) or {}).get("label") or key


def all_rules():
    """内置 + 自定义类别规则合集（给 /api/status 等展示用）。"""
    out = dict(class_rules())
    for k, v in _custom_rules().items():
        out.setdefault(k, v)
    return out


class _ClassState:
    __slots__ = ("key", "state", "hits", "start", "peak_score", "peak_time",
                 "peak_feat", "misses", "cooldown_until", "current",
                 "last_score", "gate_ok", "last_hit_end", "challenge_wins",
                 "challenge_last")

    def __init__(self, key):
        self.key = key
        self.state = STATE_IDLE
        self.hits = deque(maxlen=6)
        self.start = 0.0
        self.peak_score = 0.0
        self.peak_time = 0.0
        self.peak_feat = {}
        self.misses = 0
        self.cooldown_until = -1e9
        self.current = None
        self.last_score = 0.0
        self.gate_ok = False
        self.last_hit_end = 0.0
        self.challenge_wins = 0
        self.challenge_last = None


class PolicyEngine:
    """持续型事件的状态机策略引擎（瞬态事件仍由 pipeline.detect_transients 处理）。"""

    def __init__(self, config=None, profile=None, sensitivity=1.0, emit_mode="end"):
        cfg, mtime = load_config()
        self.cfg = config or cfg
        self._cfg_mtime = mtime
        self.profile = profile
        self.sensitivity = max(float(sensitivity), 1e-6)
        self.emit_mode = emit_mode
        self.audio_cover = None
        self.states = {}
        self.finalized = []
        self._out = []
        self._next_id = 0
        self._apply_cfg(self.cfg)

    # ---------------- 配置 / 规则 ----------------
    def _apply_cfg(self, cfg):
        self.cfg = cfg
        self.policy_cfg = cfg.get("policy") or {}
        self.cal_cfg = cfg.get("calibration") or {}
        self.groups = cfg.get("groups") or {}
        self.transient_keys = set(cfg.get("transient_keys") or [])
        self.classes_cfg = cfg.get("classes") or {}

    def _maybe_reload(self):
        try:
            mtime = RULES_PATH.stat().st_mtime_ns if RULES_PATH.exists() else None
        except OSError:
            mtime = None
        if mtime != self._cfg_mtime:
            cfg, mtime = load_config(force=True)
            self._cfg_mtime = mtime
            self._apply_cfg(cfg)

    def _rule(self, key):
        if key in self.classes_cfg:
            return self.classes_cfg[key]
        return rule_for(key)

    def set_audio_cover(self, seconds):
        self.audio_cover = seconds

    def _state(self, key):
        if key not in self.states:
            self.states[key] = _ClassState(key)
        return self.states[key]

    # ---------------- 门控 ----------------
    def _effective_min_rms(self, rule):
        v = rule.get("min_rms_db")
        if v is None:
            return None          # 自定义类不套用环境自适应响度门限
        if self.profile:
            base = self.profile.get("rms_db_median")
            if base is not None:
                # 只要求事件不比房间底噪低太多（默认允许比底噪低 6dB），
                # 不能抬高到底噪之上，否则比底噪稍轻的真实事件会被全部挡掉。
                adaptive = float(base) + float(self.cal_cfg.get("rms_margin_db", -6.0))
                v = max(float(v), adaptive)
        return v

    def _gate(self, feat, rule, ambient_like, key):
        rms = float(feat.get("rms_db", -120.0))
        if rms < float(self.policy_cfg.get("silence_floor_db", -58.0)):
            return False, "silence"
        if ambient_like and key in (self.cal_cfg.get("suppress_classes") or []):
            return False, "ambient_like"
        mr = self._effective_min_rms(rule)
        if mr is not None and rms < mr:
            return False, "min_rms_db"
        checks = (
            ("min_harmonicity", "harmonicity", 1),
            ("max_harmonicity", "harmonicity", -1),
            ("min_flatness", "flatness", 1),
            ("max_flatness", "flatness", -1),
            ("max_transient", "transient", -1),
            ("min_transient", "transient", 1),
            ("max_flux", "flux", -1),
            ("min_low_ratio", "low_ratio", 1),
            ("max_env_cv", "env_cv", -1),
        )
        for gate_key, field, sign in checks:
            lim = rule.get(gate_key)
            if lim is None:
                continue
            val = feat.get(field)
            if val is None:
                continue
            if sign > 0 and float(val) < float(lim):
                return False, gate_key
            if sign < 0 and float(val) > float(lim):
                return False, gate_key
        return True, ""

    # ---------------- 事件构造 ----------------
    def _min_duration(self, rule):
        md = float(rule.get("min_duration", 0.5))
        if self.audio_cover and self.audio_cover < md:
            md = max(0.5, min(md, 0.6 * self.audio_cover))
        return md

    def _make_event(self, key, rule, st, end):
        feat = st.peak_feat or {}
        evt = {
            "start": round(st.start, 2),
            "end": round(end, 2),
            "duration": round(max(0.0, end - st.start), 2),
            "type": key,
            "label": label_for(key),
            "score": round(float(st.peak_score), 3),
            "level": rule.get("level", "info"),
            "peak_time": round(float(st.peak_time), 2),
            "evidence": {
                "rms_db": round(float(feat.get("rms_db", 0.0)), 1),
                "transient": round(float(feat.get("transient", 0.0)), 1),
                "harmonicity": round(float(feat.get("harmonicity", 0.0)), 3),
                "flux": round(float(feat.get("flux", 0.0)), 3),
            },
            "state": STATE_ACTIVE,
        }
        if rule.get("color"):
            evt["color"] = rule["color"]
        return evt

    @staticmethod
    def _public(evt):
        if evt is None:
            return None
        out = dict(evt)
        out.pop("_eid", None)
        return out

    def _reset(self, st):
        st.state = STATE_IDLE
        st.hits.clear()
        st.misses = 0
        st.current = None
        st.peak_score = 0.0
        st.peak_feat = {}
        st.challenge_wins = 0
        st.challenge_last = None

    def _force_cooldown(self, st, now, hold_seconds):
        st.state = STATE_COOLDOWN
        st.cooldown_until = max(st.cooldown_until, now + float(hold_seconds))
        st.current = None
        st.hits.clear()
        st.misses = 0
        st.peak_score = 0.0
        st.peak_feat = {}
        st.challenge_wins = 0
        st.challenge_last = None

    def _finalize(self, st, rule, frame, emit_mode, events):
        evt = st.current
        if evt is not None:
            end = st.last_hit_end or float(frame.get("end", evt["end"]))
            evt["end"] = round(max(end, evt["start"]), 2)
            evt["duration"] = round(max(0.0, evt["end"] - evt["start"]), 2)
            evt["state"] = "ENDED"
            self.finalized.append(self._public(evt))
            if emit_mode == "end":
                events.append(self._public(evt))
        st.state = STATE_COOLDOWN
        st.cooldown_until = float(frame.get("end", 0.0)) + float(rule.get("cooldown", 0.0))
        st.current = None
        st.hits.clear()
        st.misses = 0
        st.peak_score = 0.0
        st.peak_feat = {}
        st.challenge_wins = 0
        st.challenge_last = None

    # ---------------- 仲裁 ----------------
    def _group_cfg(self, key, rule):
        gname = rule.get("group")
        if not gname:
            return None
        g = self.groups.get(gname)
        if not g or key not in (g.get("classes") or []):
            return None
        return g

    def _can_activate(self, key, score, scores, frame, rule, st, emit_mode, events):
        group = self._group_cfg(key, rule)
        if group is None:
            return True
        others = [k for k in group.get("classes", []) if k != key]
        margin = float(group.get("switch_margin",
                                 self.policy_cfg.get("switch_margin", 0.12)))
        now = float(frame.get("end", 0.0))
        actives = [k for k in others
                   if k in self.states and self.states[k].state == STATE_ACTIVE]
        if actives:
            inc_key = actives[0]
            inc_st = self.states[inc_key]
            inc_score = float(scores.get(inc_key, inc_st.last_score))
            if score >= inc_score + margin:
                if st.challenge_last is None or now - st.challenge_last <= 1.0:
                    st.challenge_wins += 1
                else:
                    st.challenge_wins = 1
                st.challenge_last = now
                need = int(group.get("switch_windows",
                                     self.policy_cfg.get("switch_windows", 4)))
                if st.challenge_wins >= need:
                    self._finalize(inc_st, self._rule(inc_key), frame, emit_mode, events)
                    self._force_cooldown(inc_st, now,
                                         group.get("hold_seconds", 6.0))
                    st.challenge_wins = 0
                    st.challenge_last = None
                    return True
                return False
            st.challenge_wins = 0
            st.challenge_last = None
            return False
        # 无 ACTIVE：如果同组另一个 CANDIDATE 当前更高，让更高的先确认
        for k in others:
            ost = self.states.get(k)
            if ost is not None and ost.state == STATE_CANDIDATE:
                osc = float(scores.get(k, ost.last_score))
                if osc > score + margin:
                    return False
        return True

    def _suppress_group_others(self, key, rule, frame, emit_mode, events):
        group = self._group_cfg(key, rule)
        if group is None:
            return
        now = float(frame.get("end", 0.0))
        for k in group.get("classes", []):
            if k == key or k not in self.states:
                continue
            ost = self.states[k]
            if ost.state == STATE_ACTIVE:
                self._finalize(ost, self._rule(k), frame, emit_mode, events)
                self._force_cooldown(ost, now, group.get("hold_seconds", 6.0))
            elif ost.state == STATE_CANDIDATE:
                self._reset(ost)

    # ---------------- 单帧推进 ----------------
    def _process_key(self, key, frame, score, feat, ambient_like, emit_mode, events):
        rule = self._rule(key)
        st = self._state(key)
        t0 = float(frame.get("start", 0.0))
        t1 = float(frame.get("end", t0))
        st.last_score = float(score)

        # 冷却推进
        if st.state == STATE_COOLDOWN:
            if t1 >= st.cooldown_until:
                self._reset(st)
            else:
                return

        gate_ok, _why = self._gate(feat, rule, ambient_like, key)
        st.gate_ok = gate_ok
        thr = float(rule.get("threshold", 0.7)) / self.sensitivity
        exit_thr = float(rule.get("exit_threshold",
                                  float(rule.get("threshold", 0.7)) * 0.8)) / self.sensitivity
        vote = rule.get("vote") or self.policy_cfg.get("vote") or {"k": 4, "n": 6}
        k_vote = max(1, int(vote.get("k", 4)))
        n_vote = max(k_vote, int(vote.get("n", 6)))
        if st.hits.maxlen != n_vote:
            st.hits = deque(st.hits, maxlen=n_vote)

        hit = bool(gate_ok and score >= thr)

        if st.state == STATE_IDLE:
            if not hit:
                return
            st.state = STATE_CANDIDATE
            st.start = t0
            st.peak_score = float(score)
            st.peak_time = t0
            st.peak_feat = feat
            st.misses = 0
            st.hits.clear()
            st.hits.append(True)
            return

        if st.state == STATE_CANDIDATE:
            st.hits.append(hit)
            if hit:
                st.misses = 0
                if score > st.peak_score:
                    st.peak_score = float(score)
                    st.peak_time = t0
                    st.peak_feat = feat
            else:
                st.misses += 1
            span = t1 - st.start
            max_cand = float(self.policy_cfg.get("max_candidate_seconds", 8.0))
            if span > max_cand and not hit:
                self._reset(st)
                return
            if sum(st.hits) >= k_vote and span >= self._min_duration(rule):
                if self._can_activate(key, score, frame.get("scores") or {}, frame,
                                      rule, st, emit_mode, events):
                    st.state = STATE_ACTIVE
                    st.misses = 0
                    st.last_hit_end = t1
                    evt = self._make_event(key, rule, st, t1)
                    self._next_id += 1
                    evt["_eid"] = self._next_id
                    st.current = evt
                    self._suppress_group_others(key, rule, frame, emit_mode, events)
                    if emit_mode == "confirm":
                        events.append(self._public(evt))
            elif st.misses >= int(rule.get("exit_misses",
                                          self.policy_cfg.get("exit_misses", 2))):
                self._reset(st)
            return

        if st.state == STATE_ACTIVE:
            if hit:
                st.misses = 0
                st.last_hit_end = t1
                if score > st.peak_score:
                    st.peak_score = float(score)
                    st.peak_time = t0
                    st.peak_feat = feat
                if st.current is not None:
                    st.current["end"] = round(t1, 2)
                    st.current["duration"] = round(max(0.0, t1 - st.start), 2)
                    st.current["score"] = round(float(st.peak_score), 3)
                    st.current["peak_time"] = round(float(st.peak_time), 2)
                    st.current["evidence"] = {
                        "rms_db": round(float(feat.get("rms_db", 0.0)), 1),
                        "transient": round(float(feat.get("transient", 0.0)), 1),
                        "harmonicity": round(float(feat.get("harmonicity", 0.0)), 3),
                        "flux": round(float(feat.get("flux", 0.0)), 3),
                    }
            else:
                st.misses += 1
                # 滞回：得分低于退出阈值或物理门控失败才算 miss
                if gate_ok and score >= exit_thr:
                    st.misses = 0
            if st.misses >= int(rule.get("exit_misses",
                                          self.policy_cfg.get("exit_misses", 2))):
                self._finalize(st, rule, frame, emit_mode, events)

    def step(self, frame, emit_mode=None):
        """推进一帧，返回本次产生的事件列表（confirm 模式确认即返回，end 模式结束时返回）。"""
        self._maybe_reload()
        emit_mode = emit_mode or self.emit_mode
        events = []
        scores = frame.get("scores") or {}
        feat = frame.get("features") or {}
        ambient_like = bool(frame.get("ambient_like"))
        keys = [k for k in scores if k != "noise" and k not in self.transient_keys]
        # 仍在活跃/候选但本帧没有得分的自定义类也要推进（按 0 分处理）
        for k, st in self.states.items():
            if k not in keys and k not in self.transient_keys and \
                    st.state in (STATE_ACTIVE, STATE_CANDIDATE):
                keys.append(k)
        for key in keys:
            score = float(scores.get(key, 0.0))
            self._process_key(key, frame, score, feat, ambient_like, emit_mode, events)
        return events

    def flush(self):
        """结束所有仍处于 ACTIVE 的事件（离线模式在帧序列结束时调用）。"""
        events = []
        for key, st in list(self.states.items()):
            if st.state == STATE_ACTIVE and st.current is not None:
                rule = self._rule(key)
                frame = {"start": st.last_hit_end, "end": st.last_hit_end}
                self._finalize(st, rule, frame, "end", events)
        return events

    # ---------------- 展示辅助 ----------------
    def display_scores(self, frame):
        """给界面用的稳定分数：只有候选/已确认的持续类才亮，其余为 0。"""
        out = {}
        scores = frame.get("scores") or {}
        for key in scores:
            if key == "noise" or key in self.transient_keys:
                continue
            st = self.states.get(key)
            if st is not None and st.state == STATE_ACTIVE:
                out[key] = float(max(st.last_score, 0.0))
            else:
                # 候选阶段不点亮界面，避免底噪尖峰造成"横跳"；确认后才亮
                out[key] = 0.0
        return out

    def snapshot(self):
        return {
            k: {"state": st.state, "score": round(float(st.last_score), 3),
                "gate": bool(st.gate_ok)}
            for k, st in self.states.items()
            if st.state != STATE_IDLE or st.last_score > 0.0
        }
