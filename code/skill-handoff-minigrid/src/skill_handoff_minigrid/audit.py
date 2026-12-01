"""Native-observation audit for NavigateTo -> PickUp and NavigateTo -> UnlockDoor."""

from __future__ import annotations

import csv
import json

import numpy as np

from .encoding import read_cell
from .env import PICKUP, TOGGLE, evaluate_action, failure_mode, make_env
from .rules import single_frame_success

COLORS = ("red", "green", "blue", "purple", "yellow", "grey")

EXPECTED = {
    "success": "success",
    "wrong_orientation": "failure",
    "hands_full": "failure",
    "missing_key": "failure",
    "wrong_key_color": "failure",
    "already_satisfied": "already_satisfied",
}


def _category(result: dict) -> str:
    if result["already_satisfied"]:
        return "already_satisfied"
    if result["success"]:
        return "success"
    return "failure"


def _layout(skill: str, case: str, color: str, other: str) -> dict:
    """Fixed geometry. The named target is the only object of its type and color."""
    base = {
        "mode": "room",
        "width": 7,
        "height": 5,
        "view": 3,
        "door_locked": True,
        "door_open": False,
        "balls": [],
        "carrying": None,
        "mission": "open the locked door",
        "seed": 0,
    }
    if skill == "pickup":
        base.update(
            {
                "door_color": other,
                "door_pos": [5, 1],
                "keys": [
                    {"color": color, "pos": [1, 2]},
                    {"color": other, "pos": [5, 3]},
                ],
                "agent_pos": [1, 3],
                "agent_dir": 3,
            }
        )
        if case == "wrong_orientation":
            base["agent_dir"] = 0
        elif case == "hands_full":
            base["carrying"] = {"type": "ball", "color": "grey" if color != "grey" else "purple"}
        elif case == "already_satisfied":
            base["keys"] = [{"color": other, "pos": [5, 3]}]
            base["carrying"] = {"type": "key", "color": color}
            base["agent_dir"] = 0
        return base
    base.update(
        {
            "door_color": color,
            "door_pos": [3, 1],
            "keys": [{"color": other, "pos": [1, 1]}],
            "agent_pos": [3, 2],
            "agent_dir": 3,
            "carrying": {"type": "key", "color": color},
        }
    )
    if case == "wrong_orientation":
        base["agent_dir"] = 0
    elif case == "hands_full":
        base["carrying"] = {"type": "ball", "color": "grey" if color != "grey" else "purple"}
    elif case == "missing_key":
        base["carrying"] = None
    elif case == "wrong_key_color":
        base["carrying"] = {"type": "key", "color": other}
        base["keys"] = []
    elif case == "already_satisfied":
        base["door_locked"] = False
        base["door_open"] = False
    return base


def _cases_for(skill: str):
    common = ("success", "wrong_orientation", "hands_full", "already_satisfied")
    if skill == "unlock":
        return common + ("missing_key", "wrong_key_color")
    return common


def _explain(obs, probe, privileged, rule_success, result) -> str:
    front = read_cell(obs["image"], probe["front_index"])
    carry = read_cell(obs["image"], probe["carry_index"])
    parts = [
        f"前方格编码={front}",
        f"手持格编码={carry}",
        f"真实前方={privileged['front']}",
        f"真实手持={privileged['carrying']}",
        f"规则预测成功={rule_success}",
        f"执行成功={result['success']}",
        f"执行前已满足={result['already_satisfied']}",
    ]
    encoded_front = probe["idx_to_object"].get(str(front[0]), str(front[0]))
    encoded_carry = probe["idx_to_object"].get(str(carry[0]), str(carry[0]))
    true_front = privileged["front"]["type"] if privileged["front"] else "empty"
    true_carry = privileged["carrying"]["type"] if privileged["carrying"] else "empty"
    if encoded_front != true_front and not (encoded_front == "empty" and true_front == "empty"):
        parts.append("前方格编码与真实前方物体不一致")
    if encoded_carry != true_carry:
        parts.append("手持格编码与真实手持物不一致")
    if encoded_front == true_front and encoded_carry == true_carry:
        parts.append("两格编码与真实物体一致，但规则谓词与单次执行结果不同")
    return "；".join(parts)


def _privileged(env) -> dict:
    from .env import front_xy

    fx, fy = front_xy(env)
    front = None
    if 0 <= fx < env.width and 0 <= fy < env.height:
        cell = env.grid.get(fx, fy)
        if cell is not None:
            front = {"type": cell.type, "color": getattr(cell, "color", None)}
            if cell.type == "door":
                front["is_locked"] = bool(cell.is_locked)
                front["is_open"] = bool(cell.is_open)
    carrying = None
    if env.carrying is not None:
        carrying = {"type": env.carrying.type, "color": env.carrying.color}
    return {"front": front, "carrying": carrying, "front_xy": [int(fx), int(fy)]}


def _random_layouts(n: int, seed: int):
    rng = np.random.default_rng(seed)
    layouts = []
    occupied_base = {(1, 1), (5, 1), (3, 1)}
    cells = [(x, y) for x in range(1, 6) for y in range(1, 4) if (x, y) not in occupied_base]
    for i in range(n):
        door = COLORS[int(rng.integers(0, len(COLORS)))]
        key = COLORS[int(rng.integers(0, len(COLORS)))]
        other = COLORS[int(rng.integers(0, len(COLORS) - 1))]
        if other == key:
            other = COLORS[-1] if key != COLORS[-1] else COLORS[0]
        carry_roll = int(rng.integers(0, 4))
        carrying = None
        keys = [{"color": key, "pos": [1, 1]}, {"color": other, "pos": [5, 1]}]
        if carry_roll == 1:
            carrying = {"type": "key", "color": key}
            keys = [{"color": other, "pos": [5, 1]}]
        elif carry_roll == 2:
            carrying = {"type": "key", "color": other}
            keys = [{"color": key, "pos": [1, 1]}]
        elif carry_roll == 3:
            ball = "grey" if door != "grey" and key != "grey" else "purple"
            carrying = {"type": "ball", "color": ball}
        pos = cells[int(rng.integers(0, len(cells)))]
        layouts.append(
            {
                "mode": "room",
                "width": 7,
                "height": 5,
                "view": 3,
                "door_color": door,
                "door_pos": [3, 1],
                "door_locked": bool(rng.integers(0, 4) != 0),
                "door_open": False,
                "keys": keys,
                "balls": [],
                "agent_pos": [int(pos[0]), int(pos[1])],
                "agent_dir": int(rng.integers(0, 4)),
                "carrying": carrying,
                "mission": "open the locked door",
                "seed": 0,
                "pickup_target": key,
                "case": "random_state",
            }
        )
    return layouts


def run_audit(probe: dict, random_n: int = 64, random_seed: int = 20261130) -> dict:
    rows = []
    examples = []
    totals = {}
    for skill in ("pickup", "unlock"):
        action = PICKUP if skill == "pickup" else TOGGLE
        for case in _cases_for(skill):
            for i, color in enumerate(COLORS):
                other = COLORS[(i + 1) % len(COLORS)]
                layout = _layout(skill, case, color, other)
                env = make_env(layout)
                obs = env.gen_obs()
                result = evaluate_action(env, action, skill, color)
                got = _category(result)
                if got != EXPECTED[case]:
                    raise RuntimeError(
                        f"setup error: {skill}/{case}/{color} executed as {got}, expected {EXPECTED[case]}: {result}"
                    )
                rule = single_frame_success(obs["image"], skill, color, probe)
                disagree = (not result["already_satisfied"]) and (rule != result["success"])
                record = {
                    "skill": skill,
                    "case": case,
                    "target_color": color,
                    "already_satisfied": result["already_satisfied"],
                    "execution_success": result["success"],
                    "rule_success": bool(rule),
                    "disagreement": bool(disagree),
                    "mode": failure_mode(env, skill, color, result),
                }
                rows.append(record)
                if disagree and len(examples) < 16:
                    priv = _privileged(env)
                    examples.append(
                        {
                            "skill": skill,
                            "case": case,
                            "target_color": color,
                            "layout": layout,
                            "action": int(action),
                            "front_cell": read_cell(obs["image"], probe["front_index"]),
                            "carry_cell": read_cell(obs["image"], probe["carry_index"]),
                            "privileged": priv,
                            "rule_predicts_success": bool(rule),
                            "execution": result,
                            "explanation": _explain(obs, probe, priv, rule, result),
                            "replay": "make_env(layout); compare single_frame_success(gen_obs) with evaluate_action",
                        }
                    )
        for layout in _random_layouts(random_n, random_seed + (0 if skill == "pickup" else 1)):
            color = layout["pickup_target"] if skill == "pickup" else layout["door_color"]
            env = make_env(layout)
            obs = env.gen_obs()
            result = evaluate_action(env, action, skill, color)
            rule = single_frame_success(obs["image"], skill, color, probe)
            disagree = (not result["already_satisfied"]) and (rule != result["success"])
            rows.append(
                {
                    "skill": skill,
                    "case": "random_state",
                    "target_color": color,
                    "already_satisfied": result["already_satisfied"],
                    "execution_success": result["success"],
                    "rule_success": bool(rule),
                    "disagreement": bool(disagree),
                    "mode": failure_mode(env, skill, color, result),
                }
            )
            if disagree and len(examples) < 16:
                priv = _privileged(env)
                examples.append(
                    {
                        "skill": skill,
                        "case": "random_state",
                        "target_color": color,
                        "layout": layout,
                        "action": int(action),
                        "front_cell": read_cell(obs["image"], probe["front_index"]),
                        "carry_cell": read_cell(obs["image"], probe["carry_index"]),
                        "privileged": priv,
                        "rule_predicts_success": bool(rule),
                        "execution": result,
                        "explanation": _explain(obs, probe, priv, rule, result),
                    }
                )
        skill_rows = [r for r in rows if r["skill"] == skill]
        compared = [r for r in skill_rows if not r["already_satisfied"]]
        totals[skill] = {
            "n": len(skill_rows),
            "already_satisfied": sum(r["already_satisfied"] for r in skill_rows),
            "compared": len(compared),
            "disagreements": sum(r["disagreement"] for r in skill_rows),
            "execution_success": sum(r["execution_success"] for r in skill_rows),
            "rule_success": sum(r["rule_success"] for r in skill_rows),
        }
    by_case = []
    for skill in ("pickup", "unlock"):
        cases = list(_cases_for(skill)) + ["random_state"]
        for case in cases:
            group = [r for r in rows if r["skill"] == skill and r["case"] == case]
            compared = [r for r in group if not r["already_satisfied"]]
            by_case.append(
                {
                    "skill": skill,
                    "case": case,
                    "n": len(group),
                    "already_satisfied": sum(bool(r["already_satisfied"]) for r in group),
                    "compared": len(compared),
                    "disagreements": sum(bool(r["disagreement"]) for r in group),
                    "execution_success": sum(bool(r["execution_success"]) for r in group),
                    "rule_success": sum(bool(r["rule_success"]) for r in group),
                }
            )
    if any(item["disagreements"] for item in totals.values()):
        explanation = (
            "只读前方格和手持格的规则与克隆状态上的真实执行存在不一致。"
            "样例里的编码和真实物体见 exp1_disagreement_examples.json。"
        )
    else:
        explanation = (
            "已安装 MiniGrid 把正前方物体写在旋转后观测的测量索引 "
            f"{probe['front_index']}，把手持物写在测量索引 {probe['carry_index']}。"
            "锁定门的状态通道测量值为 "
            f"{probe['locked_state_measured']}。"
            "只用这两格的规则，在脚本覆盖的成功、朝向错误、手满、缺钥匙、钥匙颜色错误，"
            "以及随机状态下，与真实 pickup/toggle 没有不一致。"
            "already_satisfied 已单独计数，不进入不一致分母。"
        )
    return {
        "rows": rows,
        "by_case": by_case,
        "totals": totals,
        "examples": examples,
        "explanation": explanation,
        "front_index": probe["front_index"],
        "carry_index": probe["carry_index"],
        "locked_state_measured": probe["locked_state_measured"],
    }


def write_audit(path_csv, path_json, path_examples, report: dict) -> None:
    fieldnames = [
        "skill",
        "case",
        "n",
        "already_satisfied",
        "compared",
        "disagreements",
        "execution_success",
        "rule_success",
    ]
    with open(path_csv, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(report["by_case"])
        for skill, total in report["totals"].items():
            writer.writerow(
                {
                    "skill": skill,
                    "case": "TOTAL",
                    "n": total["n"],
                    "already_satisfied": total["already_satisfied"],
                    "compared": total["compared"],
                    "disagreements": total["disagreements"],
                    "execution_success": total["execution_success"],
                    "rule_success": total["rule_success"],
                }
            )
    payload = {
        "explanation": report["explanation"],
        "totals": report["totals"],
        "by_case": report["by_case"],
        "front_index": report["front_index"],
        "carry_index": report["carry_index"],
        "locked_state_measured": report["locked_state_measured"],
        "disagreement_example_count": len(report["examples"]),
    }
    with open(path_json, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    with open(path_examples, "w", encoding="utf-8") as handle:
        json.dump(
            {
                "count": len(report["examples"]),
                "note": "空列表表示规则与真实执行没有不一致。",
                "examples": report["examples"],
            },
            handle,
            ensure_ascii=False,
            indent=2,
        )
