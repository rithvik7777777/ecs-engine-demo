import { useState, useEffect, useCallback } from "react";

// ─── SIGNAL DEFINITIONS ──────────────────────────────────────────────────────
const SIGNALS = [
  { id:"scream",   label:"Scream Classifier",      weight:0.30, group:"audio",   isZScore:false, min:0,  max:1,    step:0.01 },
  { id:"keyword",  label:"Keyword Detection",      weight:0.25, group:"audio",   isZScore:false, min:0,  max:1,    step:0.01 },
  { id:"hr",       label:"Heart Rate Z-Score",     weight:0.20, group:"physio",  isZScore:true,  min:-2, max:4,    step:0.1  },
  { id:"hrv",      label:"HRV Suppression",        weight:0.15, group:"physio",  isZScore:true,  min:-2, max:4,    step:0.1  },
  { id:"fall",     label:"Fall Detection",         weight:0.15, group:"motion",  isZScore:false, min:0,  max:1,    step:0.01 },
  { id:"routine",  label:"Routine Deviation",      weight:0.10, group:"context", isZScore:false, min:0,  max:1,    step:0.01 },
  { id:"location", label:"Location Anomaly",       weight:0.10, group:"context", isZScore:false, min:0,  max:1,    step:0.01 },
  { id:"timeRisk", label:"Time-of-Day Risk",       weight:0.08, group:"context", isZScore:false, min:0,  max:0.8,  step:0.01 },
];

const GROUP_COLORS = { audio:"#f97316", physio:"#ef4444", motion:"#f59e0b", context:"#22c55e" };

// ─── NORMALIZATION (Section 3.2) ─────────────────────────────────────────────
function normalize(id, raw) {
  const sigmoid = (x) => 1 / (1 + Math.exp(-x));
  switch (id) {
    case "hr":       return sigmoid(raw / 1.5);
    case "hrv":      return 1 - sigmoid(raw / 1.5);
    case "timeRisk": return Math.min(0.8, Math.max(0, raw));
    default:         return Math.min(1, Math.max(0, raw));
  }
}

// ─── CONTEXT SUPPRESSION (Section 4) ─────────────────────────────────────────
function getContextFactor(ctx, rawSignals) {
  const scream  = rawSignals.scream  || 0;
  const keyword = rawSignals.keyword || 0;
  const hr      = rawSignals.hr      || 0;
  const fall    = rawSignals.fall    || 0;

  const overrides = [];
  if (scream > 0.40)                                  overrides.push("Scream P > 0.40");
  if (hr < -3 && ctx.knownSafeZone)                   overrides.push("HR drop >30 bpm in 10s");
  if (fall > 0.5 && ctx.stillnessSecs > 20)           overrides.push("Fall + >20s stillness");
  if (ctx.manualSOS)                                  overrides.push("Manual SOS");
  if (overrides.length > 0) return { factor:1.5, label:"OVERRIDE", overrides, suppressed:false };

  const c1 = ctx.knownSafeZone;
  const c2 = ctx.zoneVisits >= 3;
  const c3 = ctx.exerciseWindow;
  const c4 = scream < 0.15 && keyword < 0.5;
  const c5 = ctx.aerobicPattern;
  const conds = [c1, c2, c3, c4, c5];
  const met   = conds.filter(Boolean).length;

  if (met === 5) return { factor:0.25, label:"SUPPRESSED", suppressed:true, condsMet:conds };
  if (met >= 3)  return { factor:0.60, label:"PARTIAL",    suppressed:false, condsMet:conds };
  return { factor:1.0, label:"NOMINAL", suppressed:false, condsMet:conds };
}

// ─── REASON CODE (Section 7) ─────────────────────────────────────────────────
function getReasonCode(score, bd, nulls, ctxR) {
  const g = (id) => bd.find(b => b.id === id);
  if (score >= 0.90)                                        return { code:"R01", label:"Maximum criticality — all channels elevated" };
  if (g("scream").norm > 0.7 && nulls.location === false)   return { code:"R08", label:"Confirmed scream — GPS null, audio ×1.3" };
  if (g("scream").norm > 0.7 && g("location").norm > 0.5)   return { code:"R04", label:"Audio distress + anomalous location/time" };
  if (g("fall").norm > 0.5 && g("hr").norm > 0.6)           return { code:"R05", label:"Fall + physiological spike" };
  if (g("keyword").norm > 0.5 && g("hr").norm > 0.5)        return { code:"R06", label:"Distress keyword + elevated physiology" };
  if (score >= 0.70)                                        return { code:"R03", label:"Multi-channel elevation" };
  if (score >= 0.45 && g("location").norm > 0.5)            return { code:"R07", label:"Context anomaly — location + time" };
  if (ctxR.suppressed)                                      return { code:"R10", label:"Suppression active — exercise context" };
  if (score <= 0.15)                                        return { code:"R09", label:"Nominal — no action" };
  return { code:"R02", label:"Low-level elevation — passive monitoring" };
}

// ─── RESPONSE TIER ────────────────────────────────────────────────────────────
function getResponse(score) {
  if (score >= 0.85) return { level:"SOS",     label:"SOS DISPATCH",       color:"#ef4444", action:"Immediate SOS. Transmitting last cluster hash." };
  if (score >= 0.70) return { level:"ALERT",   label:"ALERT + 60s WINDOW", color:"#f97316", action:"Alert raised. 60-second cancellation window active." };
  if (score >= 0.45) return { level:"CHECKIN", label:"SOFT CHECK-IN",      color:"#f59e0b", action:"Haptic check-in sent. Awaiting user response." };
  if (score >= 0.20) return { level:"MONITOR", label:"PASSIVE MONITOR",    color:"#38bdf8", action:"Elevated monitoring. No user-facing action." };
  return              { level:"NOMINAL", label:"NOMINAL",              color:"#22c55e", action:"All signals within personal baseline." };
}

// ─── MAIN ECS ENGINE ──────────────────────────────────────────────────────────
function runECS(rawSignals, nullFlags, ctx) {
  const ctxR = getContextFactor(ctx, rawSignals);
  const C    = ctxR.factor;
  const gpsNull = nullFlags.location === false;

  let wSum = 0, wNorm = 0;
  const bd = [];

  for (const sig of SIGNALS) {
    const avail = nullFlags[sig.id] !== false;
    const raw   = rawSignals[sig.id] || 0;
    const norm  = normalize(sig.id, raw);
    let   w     = sig.weight;
    if (gpsNull && (sig.id === "scream" || sig.id === "keyword")) w *= 1.3;

    wSum  += w * norm * (avail ? 1 : 0);
    wNorm += w * (avail ? 1 : 0);
    bd.push({ id:sig.id, label:sig.label, group:sig.group, weight:w, raw, norm, avail, contrib: w * norm * (avail ? 1 : 0) });
  }

  const rawScore = wNorm > 0 ? (wSum / wNorm) * C : 0.50;

  const audioUp   = nullFlags.scream !== false   || nullFlags.keyword !== false;
  const physioUp  = nullFlags.hr !== false       || nullFlags.hrv !== false;
  const contextUp = nullFlags.location !== false || nullFlags.timeRisk !== false;
  const chUp      = [audioUp, physioUp, contextUp].filter(Boolean).length;

  let cap = 1.0, capReason = null;
  if (chUp === 1) {
    if (audioUp)   { cap = 0.70; capReason = "Audio only — cap 0.70, 60s cancel window"; }
    if (physioUp)  { cap = 0.65; capReason = "Physio only — cap 0.65, check-in only"; }
    if (contextUp) { cap = 0.55; capReason = "Context only — cap 0.55, passive monitor"; }
  } else if (chUp === 2 && !physioUp) { cap = 0.70; capReason = "No physio — cap 0.70"; }
    else if (chUp === 2 && !audioUp)  { cap = 0.65; capReason = "No audio — cap 0.65"; }

  const score    = Math.max(0.05, Math.min(cap, rawScore));
  const rc       = getReasonCode(score, bd, nullFlags, ctxR);
  const response = getResponse(score);

  return { score, rawScore, cap, capReason, bd, ctxR, rc, response, chUp, gpsNull };
}

// ─── PRESETS (truth table, Section 8) ────────────────────────────────────────
const PRESETS = [
  { name:"Morning Run",           expected:"~0.08",
    sig:{ scream:0,    keyword:0,   hr:1.2, hrv:0.3, fall:0,   routine:0.1, location:0.05, timeRisk:0.1 },
    nul:{ scream:true, keyword:true, hr:true, hrv:true, fall:true, routine:true, location:true, timeRisk:true },
    ctx:{ knownSafeZone:true,  zoneVisits:12, exerciseWindow:true,  aerobicPattern:true,  stillnessSecs:0,  manualSOS:false } },
  { name:"Gym Workout",           expected:"~0.12",
    sig:{ scream:0.05, keyword:0,   hr:2.8, hrv:0.7, fall:0,   routine:0,   location:0,    timeRisk:0.1 },
    nul:{ scream:true, keyword:true, hr:true, hrv:true, fall:true, routine:true, location:true, timeRisk:true },
    ctx:{ knownSafeZone:true,  zoneVisits:20, exerciseWindow:true,  aerobicPattern:true,  stillnessSecs:0,  manualSOS:false } },
  { name:"Argument at Home",      expected:"~0.28",
    sig:{ scream:0.1,  keyword:0.3, hr:1.0, hrv:0.4, fall:0,   routine:0.2, location:0.1,  timeRisk:0.2 },
    nul:{ scream:true, keyword:true, hr:true, hrv:true, fall:true, routine:true, location:true, timeRisk:true },
    ctx:{ knownSafeZone:true,  zoneVisits:30, exerciseWindow:false, aerobicPattern:false, stillnessSecs:0,  manualSOS:false } },
  { name:"Unknown Area 2AM",      expected:"~0.45",
    sig:{ scream:0,    keyword:0,   hr:0.2, hrv:0.1, fall:0,   routine:0.6, location:0.75, timeRisk:0.8 },
    nul:{ scream:true, keyword:true, hr:true, hrv:true, fall:true, routine:true, location:true, timeRisk:true },
    ctx:{ knownSafeZone:false, zoneVisits:0,  exerciseWindow:false, aerobicPattern:false, stillnessSecs:0,  manualSOS:false } },
  { name:"Fall + 45s Stillness",  expected:"~0.72",
    sig:{ scream:0.3,  keyword:0,   hr:1.8, hrv:0.5, fall:1,   routine:0.4, location:0.6,  timeRisk:0.5 },
    nul:{ scream:true, keyword:true, hr:true, hrv:true, fall:true, routine:true, location:true, timeRisk:true },
    ctx:{ knownSafeZone:false, zoneVisits:0,  exerciseWindow:false, aerobicPattern:false, stillnessSecs:45, manualSOS:false } },
  { name:"Scream + GPS Off",      expected:"~0.88",
    sig:{ scream:0.94, keyword:0.8, hr:2.5, hrv:0.8, fall:0,   routine:0.5, location:0,    timeRisk:0.7 },
    nul:{ scream:true, keyword:true, hr:true, hrv:true, fall:true, routine:true, location:false, timeRisk:true },
    ctx:{ knownSafeZone:false, zoneVisits:0,  exerciseWindow:false, aerobicPattern:false, stillnessSecs:0,  manualSOS:false } },
  { name:"All Sensors Null",      expected:"0.50 safe_default",
    sig:{ scream:0, keyword:0, hr:0, hrv:0, fall:0, routine:0, location:0, timeRisk:0 },
    nul:{ scream:false, keyword:false, hr:false, hrv:false, fall:false, routine:false, location:false, timeRisk:false },
    ctx:{ knownSafeZone:false, zoneVisits:0,  exerciseWindow:false, aerobicPattern:false, stillnessSecs:0,  manualSOS:false } },
];

const INIT_SIG = { scream:0, keyword:0, hr:0, hrv:0, fall:0, routine:0, location:0, timeRisk:0 };
const INIT_NUL = { scream:true, keyword:true, hr:true, hrv:true, fall:true, routine:true, location:true, timeRisk:true };
const INIT_CTX = { knownSafeZone:false, zoneVisits:0, exerciseWindow:false, aerobicPattern:false, stillnessSecs:0, manualSOS:false };

function scoreColor(s) {
  if (s >= 0.85) return "#ef4444";
  if (s >= 0.70) return "#f97316";
  if (s >= 0.45) return "#f59e0b";
  if (s >= 0.20) return "#38bdf8";
  return "#22c55e";
}

// ─── ARC GAUGE ───────────────────────────────────────────────────────────────
function Arc({ score }) {
  const r = 50, cx = 65, cy = 65;
  const startAngle = Math.PI * 0.75;
  const sweepTotal = Math.PI * 1.5;
  const endAngle   = startAngle + sweepTotal * Math.min(1, Math.max(0, score));
  const toXY = (a) => [cx + r * Math.cos(a), cy + r * Math.sin(a)];
  const [bx, by] = toXY(startAngle + sweepTotal);
  const [sx, sy] = toXY(startAngle);
  const [ex, ey] = toXY(endAngle);
  const large     = sweepTotal * score > Math.PI ? 1 : 0;
  const col       = scoreColor(score);
  return (
    <svg width="130" height="110" viewBox="0 0 130 110">
      <path d={`M ${sx} ${sy} A ${r} ${r} 0 1 1 ${bx} ${by}`} fill="none" stroke="rgba(255,255,255,0.06)" strokeWidth="7" strokeLinecap="round"/>
      {score > 0.01 && <path d={`M ${sx} ${sy} A ${r} ${r} 0 ${large} 1 ${ex} ${ey}`} fill="none" stroke={col} strokeWidth="7" strokeLinecap="round" style={{ filter:`drop-shadow(0 0 5px ${col}90)` }}/>}
      <text x="65" y="63" textAnchor="middle" fill={col} fontSize="20" fontWeight="700" fontFamily="'IBM Plex Mono',monospace">{score.toFixed(2)}</text>
      <text x="65" y="78" textAnchor="middle" fill="rgba(255,255,255,0.3)" fontSize="8" fontFamily="'IBM Plex Mono',monospace" letterSpacing="1.5">CRITICALITY</text>
    </svg>
  );
}

export default function App() {
  const [sig, setSig]         = useState({ ...INIT_SIG });
  const [nul, setNul]         = useState({ ...INIT_NUL });
  const [ctx, setCtx]         = useState({ ...INIT_CTX });
  const [result, setResult]   = useState(null);
  const [history, setHistory] = useState([]);
  const [preset, setPreset]   = useState(null);

  const compute = useCallback(() => {
    const r = runECS(sig, nul, ctx);
    setResult(r);
    setHistory(h => [{ score:r.score, level:r.response.level, ts:new Date().toLocaleTimeString("en-GB",{hour:"2-digit",minute:"2-digit",second:"2-digit"}) }, ...h].slice(0,16));
  }, [sig, nul, ctx]);

  useEffect(() => { compute(); }, [compute]);

  const loadPreset = (p, i) => { setSig({ ...p.sig }); setNul({ ...p.nul }); setCtx({ ...p.ctx }); setPreset(i); };
  const reset = () => { setSig({ ...INIT_SIG }); setNul({ ...INIT_NUL }); setCtx({ ...INIT_CTX }); setPreset(null); };
  const updSig = (id, v) => setSig(s => ({ ...s, [id]: v }));
  const togNul = (id) => setNul(n => ({ ...n, [id]: !n[id] }));
  const updCtx = (k, v) => setCtx(c => ({ ...c, [k]: v }));

  const rc = result?.response?.color ?? "#22c55e";

  return (
    <div style={{ height:"100vh", background:"#080d18", fontFamily:"'IBM Plex Mono',monospace", color:"#c9d1d9", display:"flex", flexDirection:"column", overflow:"hidden" }}>
      <style>{`
        @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@300;400;500;600;700&display=swap');
        *{box-sizing:border-box;margin:0;padding:0}
        body{overflow:hidden}
        .grid{position:fixed;inset:0;pointer-events:none;z-index:0;
          background-image:linear-gradient(rgba(80,100,160,0.04) 1px,transparent 1px),
          linear-gradient(90deg,rgba(80,100,160,0.04) 1px,transparent 1px);background-size:36px 36px}
        @keyframes pulse{0%,100%{opacity:1}50%{opacity:0.2}}
        .pulse{animation:pulse 1.6s ease-in-out infinite}
        @keyframes flash{0%,100%{opacity:1}40%{opacity:0.15}}
        .flash{animation:flash 0.7s ease 3}
        ::-webkit-scrollbar{width:3px}
        ::-webkit-scrollbar-thumb{background:rgba(255,255,255,0.08);border-radius:2px}
        input[type=range]{-webkit-appearance:none;height:3px;border-radius:2px;outline:none;cursor:pointer}
        input[type=range]:disabled{cursor:not-allowed;opacity:0.3}
        .pb{cursor:pointer;transition:all 0.14s;border:1px solid rgba(255,255,255,0.07);background:transparent;font-family:'IBM Plex Mono',monospace;text-align:left;border-radius:4px}
        .pb:hover{background:rgba(255,255,255,0.04);border-color:rgba(255,255,255,0.15)}
        .tog{cursor:pointer;transition:all 0.14s;font-family:'IBM Plex Mono',monospace;border-radius:3px;border-style:solid}
      `}</style>
      <div className="grid"/>

      {/* Header */}
      <div style={{ position:"relative",zIndex:10,background:"rgba(8,13,24,0.98)",borderBottom:"1px solid rgba(255,255,255,0.06)",padding:"0 18px",height:46,display:"flex",alignItems:"center",gap:12,flexShrink:0 }}>
        <span style={{ color:"#22c55e",fontSize:15 }}>◈</span>
        <span style={{ color:"#e6edf3",fontSize:12,fontWeight:700,letterSpacing:"0.18em" }}>WUALT</span>
        <span style={{ color:"rgba(255,255,255,0.18)",fontSize:10 }}>ECS ENGINE — Emergency Criticality Scoring</span>
        <div style={{ marginLeft:"auto",display:"flex",alignItems:"center",gap:10 }}>
          {result && (
            <span className={result.response.level==="SOS"?"flash":""} style={{ fontSize:10,padding:"2px 9px",borderRadius:3,background:`${rc}15`,color:rc,border:`1px solid ${rc}40`,letterSpacing:"0.1em",fontWeight:600 }}>
              {result.response.label}
            </span>
          )}
          <span className="pulse" style={{ width:5,height:5,borderRadius:"50%",background:"#22c55e",display:"inline-block" }}/>
        </div>
      </div>

      <div style={{ display:"flex",flex:1,overflow:"hidden",position:"relative",zIndex:2 }}>

        {/* LEFT — Signal Inputs */}
        <div style={{ width:305,borderRight:"1px solid rgba(255,255,255,0.06)",display:"flex",flexDirection:"column",background:"rgba(5,9,16,0.95)",flexShrink:0 }}>
          <div style={{ padding:"10px 13px 7px",borderBottom:"1px solid rgba(255,255,255,0.05)",flexShrink:0 }}>
            <div style={{ fontSize:9,color:"rgba(255,255,255,0.25)",letterSpacing:"0.14em" }}>INPUT SIGNALS — drag sliders · toggle NULL for sensor failure</div>
          </div>
          <div style={{ overflow:"auto",flex:1,padding:"2px 13px 8px" }}>
            {SIGNALS.map(s => {
              const col  = GROUP_COLORS[s.group];
              const avail = nul[s.id];
              const norm = normalize(s.id, sig[s.id]);
              return (
                <div key={s.id} style={{ padding:"8px 0",borderBottom:"1px solid rgba(255,255,255,0.035)",opacity:avail?1:0.35 }}>
                  <div style={{ display:"flex",alignItems:"center",gap:8,marginBottom:5 }}>
                    <span style={{ width:7,height:7,borderRadius:"50%",background:avail?col:"#2a2a2a",display:"inline-block",flexShrink:0,boxShadow:avail?`0 0 5px ${col}70`:"none" }}/>
                    <span style={{ fontSize:10,color:avail?"#c9d1d9":"#404040",flex:1 }}>{s.label}</span>
                    <span style={{ fontSize:8,color:"rgba(255,255,255,0.22)" }}>w={s.weight}</span>
                    <button className="tog" onClick={() => togNul(s.id)} style={{ fontSize:8,padding:"1px 7px",color:avail?"#22c55e":"#ef4444",borderColor:avail?"rgba(34,197,94,0.35)":"rgba(239,68,68,0.35)",background:avail?"rgba(34,197,94,0.07)":"rgba(239,68,68,0.07)" }}>
                      {avail?"AVAIL":"NULL"}
                    </button>
                  </div>
                  <div style={{ display:"flex",alignItems:"center",gap:8,paddingLeft:15 }}>
                    <input type="range" min={s.min} max={s.max} step={s.step} value={sig[s.id]} disabled={!avail}
                      onChange={e => updSig(s.id, parseFloat(e.target.value))}
                      style={{ flex:1, accentColor:col }}/>
                    <span style={{ fontSize:11,color:col,width:42,textAlign:"right",fontWeight:600,flexShrink:0 }}>
                      {s.isZScore ? (sig[s.id]>=0?"+":"")+sig[s.id].toFixed(1)+"σ" : sig[s.id].toFixed(2)}
                    </span>
                    <span style={{ fontSize:9,color:"rgba(255,255,255,0.2)",width:30,textAlign:"right",flexShrink:0 }}>→{norm.toFixed(2)}</span>
                  </div>
                </div>
              );
            })}

            {/* Context toggles */}
            <div style={{ marginTop:12,paddingTop:10,borderTop:"1px solid rgba(255,255,255,0.06)" }}>
              <div style={{ fontSize:9,color:"rgba(255,255,255,0.25)",letterSpacing:"0.14em",marginBottom:9 }}>CONTEXT SUPPRESSION CONDITIONS (Section 4)</div>
              {[
                { k:"knownSafeZone",  l:"C1 · Known Safe Zone"     },
                { k:"exerciseWindow", l:"C3 · Exercise Window"      },
                { k:"aerobicPattern", l:"C5 · Aerobic Accel Pattern"},
                { k:"manualSOS",      l:"⚠ Manual SOS Override"    },
              ].map(({ k, l }) => (
                <div key={k} style={{ display:"flex",justifyContent:"space-between",alignItems:"center",marginBottom:7 }}>
                  <span style={{ fontSize:10,color:"#7d8590" }}>{l}</span>
                  <button className="tog" onClick={() => updCtx(k, !ctx[k])}
                    style={{ fontSize:8,padding:"2px 9px",color:ctx[k]?"#22c55e":"rgba(255,255,255,0.28)",borderColor:ctx[k]?"rgba(34,197,94,0.4)":"rgba(255,255,255,0.1)",background:ctx[k]?"rgba(34,197,94,0.08)":"transparent" }}>
                    {ctx[k]?"ON":"OFF"}
                  </button>
                </div>
              ))}
              <div style={{ display:"flex",justifyContent:"space-between",alignItems:"center",marginBottom:7 }}>
                <span style={{ fontSize:10,color:"#7d8590" }}>C2 · Zone Visits (≥3)</span>
                <div style={{ display:"flex",alignItems:"center",gap:6 }}>
                  <input type="range" min={0} max={25} value={ctx.zoneVisits} onChange={e=>updCtx("zoneVisits",+e.target.value)} style={{ width:65,accentColor:"#22c55e" }}/>
                  <span style={{ fontSize:11,fontWeight:600,color:ctx.zoneVisits>=3?"#22c55e":"#ef4444",width:18 }}>{ctx.zoneVisits}</span>
                </div>
              </div>
              <div style={{ display:"flex",justifyContent:"space-between",alignItems:"center",marginBottom:7 }}>
                <span style={{ fontSize:10,color:"#7d8590" }}>Stillness after fall</span>
                <div style={{ display:"flex",alignItems:"center",gap:6 }}>
                  <input type="range" min={0} max={120} value={ctx.stillnessSecs} onChange={e=>updCtx("stillnessSecs",+e.target.value)} style={{ width:65,accentColor:"#f59e0b" }}/>
                  <span style={{ fontSize:11,fontWeight:600,color:ctx.stillnessSecs>20?"#ef4444":"#8b949e",width:28 }}>{ctx.stillnessSecs}s</span>
                </div>
              </div>
            </div>
          </div>
          <div style={{ padding:"8px 13px",borderTop:"1px solid rgba(255,255,255,0.05)",flexShrink:0 }}>
            <button onClick={reset} style={{ width:"100%",padding:"6px",background:"rgba(255,255,255,0.03)",border:"1px solid rgba(255,255,255,0.09)",borderRadius:4,color:"rgba(255,255,255,0.4)",fontSize:9,cursor:"pointer",fontFamily:"'IBM Plex Mono',monospace",letterSpacing:"0.12em" }}>
              RESET ALL
            </button>
          </div>
        </div>

        {/* CENTER — Score + Breakdown */}
        <div style={{ flex:1,overflow:"auto",padding:"18px 20px 48px",display:"flex",flexDirection:"column",gap:14 }}>
          {result && (() => {
            const physioAvg = avg(result.bd.filter(b=>b.group==="physio"&&b.avail).map(b=>b.norm));
            const audioAvg  = avg(result.bd.filter(b=>b.group==="audio"&&b.avail).map(b=>b.norm));
            const ctxAvg    = avg(result.bd.filter(b=>b.group==="context"&&b.avail).map(b=>b.norm));
            const hrZ = sig.hr;
            const screamP = sig.scream;

            return <>
              {/* Score header */}
              <div style={{ border:`1px solid ${rc}30`,borderRadius:8,background:`${rc}07`,padding:"16px 20px",display:"flex",gap:20,alignItems:"flex-start",flexWrap:"wrap",position:"relative",overflow:"hidden" }}>
                <div style={{ position:"absolute",inset:0,background:`radial-gradient(circle at 95% 10%,${rc}10,transparent 55%)`,pointerEvents:"none" }}/>
                <Arc score={result.score}/>
                <div style={{ flex:1,minWidth:200 }}>
                  <div style={{ display:"flex",alignItems:"center",gap:8,marginBottom:8 }}>
                    <span style={{ fontSize:13,fontWeight:700,color:rc,letterSpacing:"0.06em" }}>{result.rc.code}</span>
                    <span style={{ fontSize:11,color:"#c9d1d9" }}>{result.rc.label}</span>
                  </div>
                  <div style={{ fontSize:11,color:"#6e7681",marginBottom:12,lineHeight:1.6 }}>{result.response.action}</div>
                  <div style={{ display:"flex",gap:18,flexWrap:"wrap" }}>
                    {[
                      { l:"CHANNELS",    v:`${result.chUp}/3`,          c:result.chUp<2?"#ef4444":"#22c55e" },
                      { l:"CONTEXT",     v:result.ctxR.label,           c:result.ctxR.suppressed?"#f59e0b":result.ctxR.factor>1?"#ef4444":"#38bdf8" },
                      { l:"C-FACTOR",    v:`×${result.ctxR.factor}`,    c:rc },
                      { l:"RAW SCORE",   v:result.rawScore.toFixed(3),  c:"rgba(255,255,255,0.5)" },
                      result.capReason && { l:"CAP",  v:result.cap.toFixed(2), c:"#f97316" },
                    ].filter(Boolean).map(({l,v,c}) => (
                      <div key={l}>
                        <div style={{ fontSize:8,color:"rgba(255,255,255,0.25)",letterSpacing:"0.12em",marginBottom:2 }}>{l}</div>
                        <div style={{ fontSize:11,color:c,fontWeight:600 }}>{v}</div>
                      </div>
                    ))}
                  </div>
                  {result.ctxR.suppressed && <div style={{ marginTop:10,padding:"7px 11px",background:"rgba(245,158,11,0.08)",border:"1px solid rgba(245,158,11,0.25)",borderRadius:5,fontSize:10,color:"#f59e0b" }}>⚑ All 5 suppression conditions satisfied — C = 0.25. Floor 0.05 enforced.</div>}
                  {result.ctxR.overrides?.length > 0 && <div style={{ marginTop:10,padding:"7px 11px",background:"rgba(239,68,68,0.08)",border:"1px solid rgba(239,68,68,0.28)",borderRadius:5,fontSize:10,color:"#ef4444" }}>⚡ OVERRIDE TRIGGERED: {result.ctxR.overrides.join(" · ")}</div>}
                  {result.gpsNull && <div style={{ marginTop:8,padding:"7px 11px",background:"rgba(245,158,11,0.06)",border:"1px solid rgba(245,158,11,0.2)",borderRadius:5,fontSize:10,color:"#f59e0b" }}>⬡ GPS NULL — audio weight amplified ×1.3. Last cluster hash queued for transmission.</div>}
                </div>
              </div>

              {/* Signal breakdown table */}
              <div style={{ border:"1px solid rgba(255,255,255,0.07)",borderRadius:8,overflow:"hidden" }}>
                <div style={{ padding:"8px 13px",background:"rgba(255,255,255,0.03)",borderBottom:"1px solid rgba(255,255,255,0.06)" }}>
                  <span style={{ fontSize:9,color:"rgba(255,255,255,0.28)",letterSpacing:"0.14em" }}>FORMULA: S = [ Σ(wᵢ × sᵢ × nullᵢ) / Σ(wᵢ × nullᵢ) ] × C(context)</span>
                </div>
                <div style={{ display:"grid",gridTemplateColumns:"1fr 60px 60px 70px 1fr 55px",padding:"6px 13px",background:"rgba(255,255,255,0.025)",borderBottom:"1px solid rgba(255,255,255,0.05)" }}>
                  {["SIGNAL","WEIGHT","RAW","NORM","CONTRIBUTION BAR","%"].map(h=>(
                    <span key={h} style={{ fontSize:8,color:"rgba(255,255,255,0.25)",letterSpacing:"0.1em" }}>{h}</span>
                  ))}
                </div>
                {result.bd.map(b => {
                  const col     = GROUP_COLORS[b.group];
                  const barPct  = b.norm * 100;
                  const totalW  = result.bd.filter(x=>x.avail).reduce((a,x)=>a+x.weight,0);
                  const sharePct= totalW > 0 ? (b.contrib / (result.rawScore / result.ctxR.factor || 0.01)) * 100 : 0;
                  return (
                    <div key={b.id} style={{ display:"grid",gridTemplateColumns:"1fr 60px 60px 70px 1fr 55px",padding:"8px 13px",borderBottom:"1px solid rgba(255,255,255,0.03)",alignItems:"center",opacity:b.avail?1:0.3 }}>
                      <div style={{ display:"flex",alignItems:"center",gap:7 }}>
                        <span style={{ width:6,height:6,borderRadius:"50%",background:b.avail?col:"#222",display:"inline-block",flexShrink:0,boxShadow:b.avail?`0 0 4px ${col}80`:"none" }}/>
                        <span style={{ fontSize:10,color:b.avail?"#c9d1d9":"#3a3a3a" }}>{b.label}</span>
                      </div>
                      <span style={{ fontSize:10,color:"rgba(255,255,255,0.3)" }}>{b.weight.toFixed(2)}</span>
                      <span style={{ fontSize:10,color:col }}>{b.avail ? (SIGNALS.find(s=>s.id===b.id)?.isZScore ? (b.raw>=0?"+":"")+b.raw.toFixed(1)+"σ" : b.raw.toFixed(2)) : "—"}</span>
                      <span style={{ fontSize:10,color:b.avail?col:"#333",fontWeight:600 }}>{b.avail?b.norm.toFixed(3):"NULL"}</span>
                      <div>
                        {b.avail && (
                          <div style={{ height:4,background:"rgba(255,255,255,0.05)",borderRadius:2,overflow:"hidden" }}>
                            <div style={{ width:`${barPct}%`,height:"100%",background:col,borderRadius:2,transition:"width 0.3s",boxShadow:`0 0 5px ${col}60` }}/>
                          </div>
                        )}
                      </div>
                      <span style={{ fontSize:10,color:b.avail?"rgba(255,255,255,0.35)":"#333",textAlign:"right" }}>
                        {b.avail ? Math.max(0,sharePct).toFixed(0)+"%" : "NULL"}
                      </span>
                    </div>
                  );
                })}
                <div style={{ display:"grid",gridTemplateColumns:"1fr 60px 60px 70px 1fr 55px",padding:"8px 13px",background:"rgba(255,255,255,0.025)",borderTop:"1px solid rgba(255,255,255,0.06)",alignItems:"center" }}>
                  <span style={{ fontSize:9,color:"rgba(255,255,255,0.3)",letterSpacing:"0.1em",gridColumn:"1/5" }}>FINAL SCORE (post-cap, floor 0.05)</span>
                  <span style={{ fontSize:14,fontWeight:700,color:scoreColor(result.score),gridColumn:"5/7",textAlign:"right" }}>{result.score.toFixed(4)}</span>
                </div>
                {result.capReason && <div style={{ padding:"6px 13px",background:"rgba(249,115,22,0.06)",borderTop:"1px solid rgba(249,115,22,0.15)" }}><span style={{ fontSize:9,color:"#f97316" }}>⚠ {result.capReason}</span></div>}
              </div>

              {/* Responder payload */}
              <div style={{ border:`1px solid ${rc}28`,borderRadius:8,overflow:"hidden" }}>
                <div style={{ padding:"8px 13px",background:`${rc}0d`,borderBottom:`1px solid ${rc}20`,display:"flex",alignItems:"center",gap:8 }}>
                  <span style={{ color:rc,fontSize:11 }}>⬡</span>
                  <span style={{ fontSize:9,color:rc,letterSpacing:"0.14em",fontWeight:600 }}>RESPONDER PAYLOAD — {result.rc.code}</span>
                </div>
                <div style={{ padding:"13px 15px",display:"flex",flexDirection:"column",gap:7 }}>
                  {[
                    { l:"Criticality Score", v:result.score.toFixed(2),           c:rc },
                    { l:"Reason Code",       v:`${result.rc.code} — ${result.rc.label}`, c:"#c9d1d9" },
                  ].map(({l,v,c}) => <PLRow key={l} label={l} value={v} color={c}/>)}

                  <div style={{ padding:"9px 11px",background:"rgba(255,255,255,0.03)",borderRadius:5,border:"1px solid rgba(255,255,255,0.06)",margin:"3px 0" }}>
                    <div style={{ fontSize:8,color:"rgba(255,255,255,0.25)",letterSpacing:"0.12em",marginBottom:5 }}>RESPONDER BRIEFING</div>
                    <div style={{ fontSize:11,color:"#c9d1d9",lineHeight:1.8 }}>
                      {result.response.level === "NOMINAL" || result.response.level === "MONITOR"
                        ? "All signals within acceptable range. No responder action required."
                        : [
                          screamP > 0.4 && `High-confidence scream detected (P=${screamP.toFixed(2)}).`,
                          hrZ > 1.5     && `Heart rate is ${hrZ.toFixed(1)} standard deviations above personal baseline.`,
                          sig.fall > 0.5 && `Fall signature confirmed${ctx.stillnessSecs>20?" with "+ctx.stillnessSecs+"s post-event stillness.":"."}`,
                          result.gpsNull && "GPS unavailable. Last known cluster hash transmitted. Audio weight amplified ×1.3.",
                          !result.ctxR.suppressed && result.chUp > 0 && "Suppression evaluated — not triggered.",
                        ].filter(Boolean).join(" ") || "Multi-channel elevation detected."
                      }
                    </div>
                  </div>

                  <div style={{ display:"flex",gap:20,margin:"2px 0" }}>
                    <PLRow label="Physiology" value={physioAvg.toFixed(2)} color="#ef4444"/>
                    <PLRow label="Audio"      value={audioAvg.toFixed(2)}  color="#f97316"/>
                    <PLRow label="Context"    value={ctxAvg.toFixed(2)}    color="#22c55e"/>
                  </div>
                  {[
                    { l:"GPS Status",        v:result.gpsNull?"UNAVAILABLE — last cluster hash queued":"ACTIVE",  c:result.gpsNull?"#f59e0b":"#22c55e" },
                    { l:"Suppression",       v:result.ctxR.suppressed?`ACTIVE (×${result.ctxR.factor})`:`EVALUATED — not triggered (×${result.ctxR.factor})`, c:result.ctxR.suppressed?"#f59e0b":"#22c55e" },
                    { l:"Data Completeness", v:`${result.chUp}/3 channels available`, c:result.chUp<2?"#ef4444":"#c9d1d9" },
                  ].map(({l,v,c}) => <PLRow key={l} label={l} value={v} color={c}/>)}
                </div>
              </div>
            </>;
          })()}
        </div>

        {/* RIGHT — Presets + History */}
        <div style={{ width:228,borderLeft:"1px solid rgba(255,255,255,0.06)",display:"flex",flexDirection:"column",background:"rgba(5,9,16,0.95)",flexShrink:0 }}>
          <div style={{ padding:"10px 11px 7px",borderBottom:"1px solid rgba(255,255,255,0.05)",flexShrink:0 }}>
            <div style={{ fontSize:9,color:"rgba(255,255,255,0.25)",letterSpacing:"0.14em" }}>SCENARIO PRESETS (§8)</div>
          </div>
          <div style={{ overflow:"auto",flex:1,padding:"7px 9px" }}>
            {PRESETS.map((p,i) => (
              <button key={i} className="pb" onClick={()=>loadPreset(p,i)}
                style={{ width:"100%",padding:"8px 9px",marginBottom:5,borderColor:preset===i?"rgba(255,255,255,0.18)":"rgba(255,255,255,0.07)",background:preset===i?"rgba(255,255,255,0.05)":"transparent" }}>
                <div style={{ fontSize:10,color:preset===i?"#e6edf3":"#7d8590",marginBottom:2,fontWeight:preset===i?600:400 }}>{p.name}</div>
                <div style={{ fontSize:8,color:"rgba(255,255,255,0.22)" }}>Expected: {p.expected}</div>
              </button>
            ))}

            <div style={{ marginTop:10,paddingTop:9,borderTop:"1px solid rgba(255,255,255,0.05)" }}>
              <div style={{ fontSize:9,color:"rgba(255,255,255,0.25)",letterSpacing:"0.14em",marginBottom:7,display:"flex",justifyContent:"space-between" }}>
                <span>SCORE HISTORY</span>
                <button onClick={()=>setHistory([])} style={{ fontSize:8,color:"rgba(255,255,255,0.18)",background:"none",border:"none",cursor:"pointer",fontFamily:"'IBM Plex Mono',monospace" }}>CLR</button>
              </div>
              {history.length===0 && <div style={{ fontSize:9,color:"rgba(255,255,255,0.15)",textAlign:"center",padding:"6px 0" }}>Adjust signals to log</div>}
              {history.map((h,i) => (
                <div key={i} style={{ display:"flex",alignItems:"center",gap:7,marginBottom:5,opacity:Math.max(0.2,1-i*0.055) }}>
                  <span style={{ fontSize:8,color:"rgba(255,255,255,0.18)",width:52,flexShrink:0 }}>{h.ts}</span>
                  <div style={{ flex:1,height:2,background:"rgba(255,255,255,0.05)",borderRadius:1,overflow:"hidden" }}>
                    <div style={{ width:`${h.score*100}%`,height:"100%",background:scoreColor(h.score),transition:"width 0.3s" }}/>
                  </div>
                  <span style={{ fontSize:10,color:scoreColor(h.score),width:28,textAlign:"right",fontWeight:600 }}>{h.score.toFixed(2)}</span>
                </div>
              ))}
            </div>

            <div style={{ marginTop:10,paddingTop:9,borderTop:"1px solid rgba(255,255,255,0.05)" }}>
              <div style={{ fontSize:9,color:"rgba(255,255,255,0.25)",letterSpacing:"0.14em",marginBottom:7 }}>DEGRADATION MATRIX (§5)</div>
              {[
                ["All channels",     "1.00","#22c55e"],
                ["Physio + Audio",   "1.00","#22c55e"],
                ["Physio + Context", "0.65","#f59e0b"],
                ["Audio + Context",  "0.70","#f59e0b"],
                ["Physio only",      "0.65","#f97316"],
                ["Audio only",       "0.70","#f97316"],
                ["All null",         "0.50","#ef4444"],
              ].map(([l,v,c]) => (
                <div key={l} style={{ display:"flex",justifyContent:"space-between",marginBottom:5 }}>
                  <span style={{ fontSize:9,color:"rgba(255,255,255,0.3)" }}>{l}</span>
                  <span style={{ fontSize:9,color:c,fontWeight:600 }}>cap {v}</span>
                </div>
              ))}
            </div>
          </div>
        </div>

      </div>
    </div>
  );
}

function avg(arr) { return arr.length ? arr.reduce((a,b)=>a+b,0)/arr.length : 0; }
function PLRow({ label, value, color }) {
  return (
    <div style={{ display:"flex",gap:10,alignItems:"baseline",flexWrap:"wrap" }}>
      <span style={{ fontSize:8,color:"rgba(255,255,255,0.28)",letterSpacing:"0.1em",minWidth:115,flexShrink:0 }}>{label}:</span>
      <span style={{ fontSize:11,color:color||"#c9d1d9" }}>{value}</span>
    </div>
  );
}
