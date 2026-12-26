"""Export a standalone, self-contained HTML visual replay + training curves viewer.

Generates an interactive HTML file you can open in any browser to visually watch
your trained BalatroTransformer play (cards, jokers, shop, chip progress bar,
top-3 policy probabilities, Critic V(s) timeline, and training curves).

Usage:
    uv run python export_replay.py --checkpoint checkpoints/balatro_ppo_best.pt --seed 207
    # Then open replay.html in your browser!
"""

from __future__ import annotations

import argparse
import csv
import json
import os

import numpy as np
import torch

from jackdaw.env import ActionType, BalatroGymnasiumEnv, DirectAdapter

from eval_play import fmt_action, load_model
from model import BossBlindCache, encode_action_tables, enrich_obs_inplace
from train_ppo import make_reward

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Balatro RL Replay Viewer</title>
  <style>
    :root {
      --bg: #0f172a; --card: #1e293b; --border: #334155; --fg: #f1f5f9;
      --muted: #94a3b8; --primary: #38bdf8; --success: #22c55e;
      --warning: #f59e0b; --error: #ef4444; --c2: #a78bfa; --c3: #f472b6;
    }
    * { box-sizing: border-box; }
    body { margin: 0; font-family: system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--fg); }
    .wrap { max-width: 1000px; margin: 0 auto; padding: 20px; display: flex; flex-direction: column; gap: 14px; }
    .panel { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 14px; }
    .row { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; justify-content: space-between; }
    .grid { display: grid; gap: 10px; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); }
    .grid2 { display: grid; gap: 12px; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); }
    button, select { background: var(--bg); color: var(--fg); border: 1px solid var(--border); border-radius: 6px; padding: 6px 12px; cursor: pointer; font-size: 13px; }
    button.primary { background: var(--primary); color: #0f172a; border-color: var(--primary); font-weight: 600; }
    .muted { color: var(--muted); font-size: 12px; }
    .mono { font-family: ui-monospace, SFMono-Regular, monospace; }
    .cards { display: flex; flex-wrap: wrap; gap: 10px; justify-content: center; align-items: center; min-height: 130px; padding: 14px 0; }
    .pcard { width: 64px; height: 96px; border-radius: 8px; background: #f8fafc; color: #0f172a; border: 2px solid var(--border); padding: 6px; display: flex; flex-direction: column; justify-content: space-between; transition: transform 160ms; }
    .pcard.hearts { color: #dc2626; }
    .pcard.diamonds { color: #d97706; }
    .pcard.clubs { color: #1d4ed8; }
    .pcard.sel { transform: translateY(-14px); border-color: var(--primary); box-shadow: 0 0 0 2px var(--primary); }
    .pcard.sel.discard { border-color: var(--warning); box-shadow: 0 0 0 2px var(--warning); }
    .pcard.hidden-card { background: #334155; color: #cbd5e1; align-items: center; justify-content: center; }
    .pcard.debuff { opacity: 0.55; }
    .tile { min-width: 120px; border-radius: 8px; background: var(--bg); border: 2px solid var(--border); padding: 10px; text-align: center; font-size: 12px; }
    .tile.active { border-color: var(--primary); box-shadow: 0 0 0 2px var(--primary); }
    .pill { padding: 5px 10px; border-radius: 6px; background: var(--bg); border: 1px solid var(--border); font-size: 12px; }
    .pill.active { border-color: var(--primary); }
    .bar-bg { width: 100%; height: 10px; border-radius: 99px; background: var(--bg); overflow: hidden; margin-top: 6px; }
    .bar-fill { height: 100%; border-radius: 99px; transition: width 180ms; }
    .hidden { display: none; }
  </style>
</head>
<body>
<div class="wrap">
  <div class="row">
    <div>
      <h2 style="margin:0">Balatro RL Replay Viewer</h2>
      <div id="sub" class="muted"></div>
    </div>
    <div style="display:flex; gap:8px">
      <button id="t-replay" class="primary">Run Replay</button>
      <button id="t-curves">Training Curves</button>
    </div>
  </div>

  <div id="v-replay" style="display:flex; flex-direction:column; gap:12px">
    <div class="panel">
      <div class="row">
        <div style="display:flex; gap:6px; align-items:center">
          <button id="prev">◀ Prev</button>
          <button id="play" class="primary">▶ Play</button>
          <button id="next">Next ▶</button>
          <select id="spd"><option value="1200">0.75×</option><option value="800" selected>1×</option><option value="350">2×</option><option value="150">4×</option></select>
        </div>
        <div class="mono" style="font-size:13px"><span id="steplbl"></span> · <span id="phaselbl" class="muted"></span></div>
      </div>
      <input id="scrub" type="range" min="0" max="0" value="0" style="width:100%; margin-top:10px; accent-color:var(--primary)" />
    </div>

    <div class="grid">
      <div class="panel"><div class="muted">Ante / Blind</div><div id="h-ante" style="font-weight:600;margin-top:4px"></div></div>
      <div class="panel" style="grid-column: span 2"><div class="row"><span class="muted">Blind Progress</span><span id="h-chips" class="mono" style="font-size:12px"></span></div><div class="bar-bg"><div id="h-bar" class="bar-fill" style="width:0%;background:var(--primary)"></div></div></div>
      <div class="panel"><div class="muted">Hands / Discards</div><div id="h-hd" class="mono" style="font-weight:600;margin-top:4px"></div></div>
      <div class="panel"><div class="muted">Money / Return</div><div id="h-mon" class="mono" style="font-weight:600;margin-top:4px"></div></div>
    </div>

    <div class="grid2">
      <div class="panel"><div class="muted" style="margin-bottom:8px">Jokers</div><div id="jokers" style="display:flex;flex-wrap:wrap;gap:6px"></div></div>
      <div class="panel"><div class="muted" style="margin-bottom:8px">Consumables</div><div id="cons" style="display:flex;flex-wrap:wrap;gap:6px"></div></div>
    </div>

    <div class="panel">
      <div class="row"><span id="ttitle" class="muted" style="text-transform:uppercase;font-weight:600"></span><span id="banner" class="pill hidden"></span></div>
      <div id="table" class="cards"></div>
    </div>

    <div class="grid2">
      <div class="panel"><div class="row"><span class="muted">POLICY TOP 3</span><span id="srew" class="mono" style="font-size:12px"></span></div><div id="top3" style="margin-top:10px;display:flex;flex-direction:column;gap:8px"></div></div>
      <div class="panel"><div class="row"><span class="muted">CRITIC V(s) & RETURN</span><span id="vread" class="mono" style="font-size:12px"></span></div><div id="vchart" style="margin-top:6px"></div></div>
    </div>
  </div>

  <div id="v-curves" class="hidden grid2">
    <div class="panel"><div class="muted">MEAN ROUNDS BEATEN</div><div id="c-rounds"></div></div>
    <div class="panel"><div class="muted">MEAN RETURN</div><div id="c-ret"></div></div>
    <div class="panel"><div class="muted">POLICY ENTROPY</div><div id="c-ent"></div></div>
    <div class="panel"><div class="muted">MAX ANTE REACHED</div><div id="c-ante"></div></div>
  </div>
</div>
<script>
const DATA = __DATA_JSON__;
const SYM = { Spades: "♠", Hearts: "♥", Diamonds: "♦", Clubs: "♣" };
const R = { Ace:"A", King:"K", Queen:"Q", Jack:"J", "10":"10", "9":"9", "8":"8", "7":"7", "6":"6", "5":"5", "4":"4", "3":"3", "2":"2" };
const pretty = k => (k || "?").replace(/^(j_|c_|v_|p_)/, "").replace(/_/g, " ").replace(/\\b\\w/g, c => c.toUpperCase());
const run = DATA.run, frames = run.frames;
let idx = 0, timer = null;
document.getElementById("sub").textContent = `Checkered Deck · Seed ${run.seed} · Step ${run.ckpt_step.toLocaleString()} · Ante ${run.ante} (${run.rounds} blinds, return ${run.total_reward})`;
const scrub = document.getElementById("scrub"); scrub.max = Math.max(0, frames.length - 1);

function lineSvg(el, xs, ys, col, fmt) {
  const W=420, H=150, P=32;
  if (!xs.length) { document.getElementById(el).innerHTML = "<div class='muted'>No metrics yet</div>"; return; }
  const minX=Math.min(...xs), maxX=Math.max(...xs), minY=Math.min(...ys), maxY=Math.max(...ys);
  const sX=Math.max(maxX-minX,1), sY=Math.max(maxY-minY,0.1);
  const xOf=x=>P+((x-minX)/sX)*(W-2*P), yOf=y=>H-P-((y-minY)/sY)*(H-2*P);
  const pts=xs.map((x,i)=>`${xOf(x).toFixed(1)},${yOf(ys[i]).toFixed(1)}`).join(" ");
  document.getElementById(el).innerHTML = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:150px">
    <line x1="${P}" y1="${H-P}" x2="${W-P}" y2="${H-P}" stroke="var(--border)"/>
    <polyline fill="none" stroke="${col}" stroke-width="2.2" points="${pts}"/>
    <text x="${P}" y="${P-8}" font-size="12" fill="var(--muted)">${fmt(maxY)}</text>
    <text x="${W-P}" y="${P-8}" text-anchor="end" font-size="12" fill="${col}">now: ${fmt(ys[ys.length-1])}</text>
    <text x="${W-P}" y="${H-10}" text-anchor="end" font-size="12" fill="var(--muted)">${Math.round(maxX/1000)}k steps</text>
  </svg>`;
}

function render() {
  const f = frames[idx];
  scrub.value = idx;
  document.getElementById("steplbl").textContent = `Step ${f.step} / ${frames.length - 1}`;
  document.getElementById("phaselbl").textContent = f.phase.replace(/_/g, " ");
  document.getElementById("h-ante").textContent = `Ante ${f.ante} · ${f.blind_name}`;
  const chips = f.scored_hand ? f.after_chips : f.chips;
  if (f.target > 0) {
    document.getElementById("h-chips").textContent = `${Math.round(chips).toLocaleString()} / ${Math.round(f.target).toLocaleString()}`;
    document.getElementById("h-bar").style.width = `${Math.min(100, (chips / f.target) * 100)}%`;
    document.getElementById("h-bar").style.background = f.cleared ? "var(--success)" : "var(--primary)";
  } else {
    document.getElementById("h-chips").textContent = f.chips > 0 ? `${Math.round(f.chips).toLocaleString()} scored` : "Between Blinds";
    document.getElementById("h-bar").style.width = f.phase === "round_eval" ? "100%" : "0%";
  }
  document.getElementById("h-hd").textContent = `${f.hands_left} H · ${f.discards_left} D`;
  document.getElementById("h-mon").textContent = `$${f.dollars} · ${f.cum_reward >= 0 ? "+" : ""}${f.cum_reward.toFixed(2)}`;
  document.getElementById("jokers").innerHTML = f.jokers.length ? f.jokers.map((j,i)=>`<span class="pill ${f.action_type.includes("Joker")&&f.sel_ent===i?"active":""}">${pretty(j.k)}</span>`).join("") : "<span class='muted'>None</span>";
  document.getElementById("cons").innerHTML = f.cons.length ? f.cons.map((c,i)=>`<span class="pill ${f.action_type.includes("Consumable")&&f.sel_ent===i?"active":""}">${pretty(c)}</span>`).join("") : "<span class='muted'>Empty</span>";

  const ban = document.getElementById("banner");
  if (f.scored_hand) {
    ban.classList.remove("hidden");
    ban.textContent = f.cleared ? `${f.scored_hand} → BLIND CLEARED!` : `${f.scored_hand} (+${Math.round(f.after_chips - f.chips).toLocaleString()})`;
    ban.style.borderColor = f.cleared ? "var(--success)" : "var(--border)";
  } else if (idx === frames.length - 1) {
    ban.classList.remove("hidden");
    ban.textContent = run.won ? "WON (ANTE 8 CLEARED!)" : "GAME OVER";
    ban.style.borderColor = run.won ? "var(--success)" : "var(--error)";
  } else ban.classList.add("hidden");

  const tt = document.getElementById("ttitle"), tb = document.getElementById("table"), sel = new Set(f.sel_cards || []);
  if (f.phase === "selecting_hand") {
    tt.textContent = `Hand (${f.hand.length}) · Raised = ${f.action_type}`;
    tb.innerHTML = f.hand.map((c,i) => {
      const sc = sel.has(i) ? (f.action_type === "Discard" ? "sel discard" : "sel") : "";
      if (c.fd) return `<div class="pcard hidden-card ${sc}"><b>?</b></div>`;
      const cls = (c.s || "").toLowerCase();
      return `<div class="pcard ${cls} ${sc} ${c.db?"debuff":""}">
        <div style="display:flex;justify-content:space-between;font-weight:700;font-size:12px"><span>${R[c.r]||c.r}</span><span>${c.db?"✕":""}</span></div>
        <div style="font-size:26px;text-align:center;line-height:1">${SYM[c.s]||""}</div>
        <div style="text-align:right;font-weight:700;font-size:12px">${R[c.r]||c.r}</div>
      </div>`;
    }).join("");
  } else if (f.phase === "shop") {
    tt.textContent = `Shop ($${f.dollars})`;
    const tile = (k,c,kind,a) => `<div class="tile ${a?"active":""}"><div class="muted">${kind}</div><div style="font-weight:600;margin:4px 0">${pretty(k)}</div><div class="mono" style="color:var(--warning)">$${c}</div></div>`;
    tb.innerHTML = [
      ...f.shop_cards.map((x,i)=>tile(x.k,x.c,"Card",(f.action_type==="BuyCard"||f.action_type==="BuyAndUse")&&f.sel_ent===i)),
      ...f.shop_vouch.map((x,i)=>tile(x.k,x.c,"Voucher",f.action_type==="RedeemVoucher"&&f.sel_ent===i)),
      ...f.shop_packs.map((x,i)=>tile(x.k,x.c,"Booster",f.action_type==="OpenBooster"&&f.sel_ent===i)),
    ].join("") || "<span class='muted'>Empty shop</span>";
  } else if (f.phase === "pack_opening") {
    tt.textContent = `${f.pack_kind||"Booster"} Pack`;
    tb.innerHTML = f.pack.map((x,i)=>`<div class="tile ${f.action_type==="PickPackCard"&&f.sel_ent===i?"active":""}"><div class="muted">Choice ${i+1}</div><div style="font-weight:600;margin-top:4px">${x.k&&x.k!=="c_base"?pretty(x.k):(R[x.r]||x.r)+(SYM[x.s]||"")}</div></div>`).join("");
  } else {
    tt.textContent = f.phase.replace(/_/g, " ");
    tb.innerHTML = `<div class="tile active" style="padding:16px 28px"><div class="muted">${f.phase.replace(/_/g," ")}</div><div style="font-size:15px;font-weight:600;margin-top:4px">${f.action_text}</div></div>`;
  }

  document.getElementById("srew").textContent = `r = ${f.reward>=0?"+":""}${f.reward.toFixed(3)}`;
  document.getElementById("vread").textContent = `V(s) = ${f.value>=0?"+":""}${f.value.toFixed(2)}`;
  document.getElementById("top3").innerHTML = f.top3.map(([t,p],i)=>`<div>
    <div class="row" style="font-size:12px"><span style="${i===0?"font-weight:600":"color:var(--muted)"}">${i===0?"▶ ":""}${t}</span><span class="mono">${p.toFixed(1)}%</span></div>
    <div class="bar-bg" style="height:6px;margin-top:3px"><div class="bar-fill" style="width:${Math.min(100,p)}%;background:${i===0?"var(--primary)":"var(--muted)"}"></div></div>
  </div>`).join("");

  const W=420, H=105, P=16, vs=frames.map(x=>x.value), rs=frames.map(x=>x.cum_reward);
  const lo=Math.min(...vs,...rs,0), hi=Math.max(...vs,...rs,1), sp=Math.max(hi-lo,0.1);
  const xOf=i=>P+(i/Math.max(frames.length-1,1))*(W-2*P), yOf=v=>H-P-((v-lo)/sp)*(H-2*P);
  document.getElementById("vchart").innerHTML = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:105px">
    <polyline fill="none" stroke="var(--c2)" stroke-width="1.5" opacity="0.7" points="${rs.map((v,i)=>`${xOf(i).toFixed(1)},${yOf(v).toFixed(1)}`).join(" ")}"/>
    <polyline fill="none" stroke="var(--primary)" stroke-width="2" points="${vs.map((v,i)=>`${xOf(i).toFixed(1)},${yOf(v).toFixed(1)}`).join(" ")}"/>
    <circle cx="${xOf(idx).toFixed(1)}" cy="${yOf(vs[idx]).toFixed(1)}" r="4" fill="var(--primary)"/>
  </svg>`;
}

const stop = () => { if (timer) { clearInterval(timer); timer = null; } document.getElementById("play").textContent = "▶ Play"; };
const toggle = () => {
  if (timer) { stop(); return; }
  if (idx >= frames.length - 1) idx = 0;
  document.getElementById("play").textContent = "⏸ Pause";
  timer = setInterval(() => { if (idx < frames.length - 1) { idx++; render(); } else stop(); }, Number(document.getElementById("spd").value));
};
document.getElementById("play").onclick = toggle;
document.getElementById("prev").onclick = () => { stop(); if (idx > 0) { idx--; render(); } };
document.getElementById("next").onclick = () => { stop(); if (idx < frames.length - 1) { idx++; render(); } };
document.getElementById("spd").onchange = () => { if (timer) { stop(); toggle(); } };
scrub.oninput = e => { stop(); idx = Number(e.target.value); render(); };
document.addEventListener("keydown", e => {
  if (e.key === "ArrowRight") { stop(); if (idx < frames.length - 1) { idx++; render(); } }
  else if (e.key === "ArrowLeft") { stop(); if (idx > 0) { idx--; render(); } }
  else if (e.key === " ") { e.preventDefault(); toggle(); }
});
document.getElementById("t-replay").onclick = () => {
  document.getElementById("v-replay").classList.remove("hidden"); document.getElementById("v-curves").classList.add("hidden");
  document.getElementById("t-replay").classList.add("primary"); document.getElementById("t-curves").classList.remove("primary");
};
document.getElementById("t-curves").onclick = () => {
  stop();
  document.getElementById("v-curves").classList.remove("hidden"); document.getElementById("v-replay").classList.add("hidden");
  document.getElementById("t-curves").classList.add("primary"); document.getElementById("t-replay").classList.remove("primary");
  const m = DATA.metrics || [], s = m.map(x => Number(x.global_step));
  lineSvg("c-rounds", s, m.map(x => Number(x.mean_rounds)), "var(--primary)", v => v.toFixed(2));
  lineSvg("c-ret", s, m.map(x => Number(x.mean_return)), "var(--success)", v => v.toFixed(2));
  lineSvg("c-ent", s, m.map(x => Number(x.entropy)), "var(--warning)", v => v.toFixed(2));
  lineSvg("c-ante", s, m.map(x => Number(x.max_ante)), "var(--c2)", v => `Ante ${Math.round(v)}`);
};
render();
</script>
</body>
</html>
"""


def record_run(env: BalatroGymnasiumEnv, model, ckpt: dict, seed: int, greedy: bool) -> dict:
    obs, _ = env.reset(seed=seed)
    frames = []
    tot_r = 0.0
    boss_cache = BossBlindCache()
    while True:
        pv = env.player_view()
        raw_table = env._core.action_table()
        enrich_obs_inplace(obs, env.game, boss_cache=boss_cache)
        b_obs = {k: np.expand_dims(v, 0) for k, v in obs.items()}
        cands = encode_action_tables([raw_table], b_obs["shop_item"], b_obs["entity_counts"])
        with torch.no_grad():
            obs_t = {k: torch.as_tensor(v, dtype=torch.float32) for k, v in b_obs.items()}
            h, val = model.encode_state(obs_t)
            logits = model.score_candidates(
                h, {k: torch.as_tensor(v) for k, v in cands.items()}, obs_t
            )[0]
            probs = torch.softmax(logits, dim=-1)
            topk = torch.topk(probs, min(3, len(raw_table)))
            if greedy:
                act_idx = int(topk.indices[0].item())
            else:
                act_idx = int(torch.distributions.Categorical(logits=logits).sample().item())
            top3 = [
                (fmt_action(raw_table[int(i)], pv), round(float(p) * 100, 1))
                for i, p in zip(topk.indices, topk.values)
            ]
            v_est = round(float(val[0].item()), 3)

        chosen = raw_table[act_idx]
        g, rnd, bl = pv["game"], pv["current_round"], pv.get("blind") or {}
        shop = pv.get("shop") or {}
        pack_obj = pv.get("pack") or {}
        pack_cards = pack_obj.get("cards", []) if isinstance(pack_obj, dict) else []

        frame = {
            "step": len(frames),
            "phase": pv.get("phase", ""),
            "ante": g["ante"],
            "round": g["round"],
            "dollars": g["dollars"],
            "chips": float(g["chips"]),
            "target": float(bl.get("chips") or 0),
            "blind_name": bl.get("name") or g.get("blind_on_deck") or "",
            "hands_left": rnd["hands_left"],
            "discards_left": rnd["discards_left"],
            "hand": [
                {
                    "r": c.get("rank"),
                    "s": c.get("suit"),
                    "ed": c.get("edition"),
                    "db": bool(c.get("debuff")),
                    "fd": bool(c.get("face_down")),
                }
                for c in (pv.get("hand") or [])
            ],
            "jokers": [{"k": j["key"], "ed": j.get("edition")} for j in (pv.get("jokers") or [])],
            "cons": [c["key"] for c in (pv.get("consumables") or [])],
            "shop_cards": [{"k": x["key"], "c": x["cost"]} for x in (shop.get("jokers") or [])],
            "shop_vouch": [{"k": x["key"], "c": x["cost"]} for x in (shop.get("vouchers") or [])],
            "shop_packs": [{"k": x["key"], "c": x["cost"]} for x in (shop.get("boosters") or [])],
            "pack_kind": pack_obj.get("kind") if isinstance(pack_obj, dict) else None,
            "pack": [{"k": x.get("key"), "r": x.get("rank"), "s": x.get("suit")} for x in pack_cards],
            "action_type": ActionType(chosen[0]).name,
            "action_text": fmt_action(chosen, pv),
            "sel_cards": list(chosen[2]) if chosen[2] else [],
            "sel_ent": chosen[1],
            "prob": top3[0][1],
            "top3": top3,
            "value": v_est,
        }
        obs, r, term, trunc, info = env.step(act_idx)
        tot_r += float(r)
        pv_after = env.player_view()
        frame["reward"] = round(float(r), 4)
        frame["cum_reward"] = round(tot_r, 3)
        frame["scored_hand"] = (
            pv_after["game"].get("last_hand_played") if chosen[0] == ActionType.PlayHand else None
        )
        frame["after_chips"] = float(pv_after["game"]["chips"])
        frame["cleared"] = chosen[0] == ActionType.PlayHand and pv_after.get("phase") == "round_eval"
        frames.append(frame)

        if term or trunc:
            return {
                "seed": seed,
                "ckpt_step": ckpt.get("global_step", 0),
                "ante": int(info.get("balatro/ante_reached", g["ante"])),
                "rounds": int(info.get("balatro/rounds_beaten", 0)),
                "won": bool(info.get("balatro/won", False)),
                "total_reward": round(tot_r, 2),
                "frames": frames,
            }


def main() -> None:
    p = argparse.ArgumentParser(description="Export an interactive HTML replay of a Balatro run.")
    p.add_argument("--checkpoint", type=str, default="checkpoints/balatro_ppo_best.pt")
    p.add_argument("--deck", type=str, default="b_checkered")
    p.add_argument("--stake", type=int, default=1)
    p.add_argument("--seed", type=int, default=207)
    p.add_argument("--best-of", type=int, default=1, help="Try N seeds and export the best run")
    p.add_argument("--sample", action="store_true")
    p.add_argument("--metrics-csv", type=str, default="checkpoints/metrics.csv")
    p.add_argument("--out", type=str, default="replay.html")
    args = p.parse_args()

    ckpt_path = args.checkpoint
    if not os.path.exists(ckpt_path):
        ckpt_path = "checkpoints/balatro_ppo.pt"
    model, ckpt = load_model(ckpt_path, torch.device("cpu"))
    env = BalatroGymnasiumEnv(
        adapter_factory=DirectAdapter,
        back_keys=[args.deck],
        stakes=[args.stake],
        reward_fn=make_reward(),
    )

    runs = [record_run(env, model, ckpt, args.seed + i, not args.sample) for i in range(args.best_of)]
    best = max(runs, key=lambda d: (d["rounds"], d["total_reward"]))

    metrics = []
    if args.metrics_csv and os.path.exists(args.metrics_csv):
        with open(args.metrics_csv) as f:
            metrics = list(csv.DictReader(f))

    html = HTML_TEMPLATE.replace("__DATA_JSON__", json.dumps({"run": best, "metrics": metrics}))
    with open(args.out, "w") as f:
        f.write(html)
    print(
        f"Wrote {args.out}: seed={best['seed']}, ckpt_step={best['ckpt_step']:,}, "
        f"ante={best['ante']}, rounds={best['rounds']}, frames={len(best['frames'])}"
    )


if __name__ == "__main__":
    main()
