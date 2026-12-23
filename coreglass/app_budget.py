"""The Token budget screen of the app: `budget-cdf` with its curves, and the sign-flip guard above them (Workbook #331).

The guard is the point of the command, so each finding is shown first and in words. A flip in the token costs has no row
in the table, and is only there. A row without a budget is "no limit": the "–" of the other tables means "not captured".
"""

SCREENS = [
    {"id": "budget", "title": "Token budget", "about": "How many attempts does each of two models solve within a budget of "
                                                       "output tokens, and does the choice of tasks decide who leads?",
     "cards": [
         {"command": "budget-cdf", "title": "Compare two models",
          "about": "Give a budget that matters to you. The sign-flip guard checks the budgets of the report and no others. "
                   "Exit 1 means that it found something.",
          "fields": ["path", "--budget", "--emit", "--json"]}]},
]

JS = r"""
// -- token budget ------------------------------------------------------------------------------------------------------
const budgetNumber=v=>Number(v).toLocaleString('en-US',{maximumFractionDigits:v<100?2:0});
const budgetPoints=v=>(v>0?'+':'')+(100*v).toFixed(1);
const budgetLimit=b=>b===null?'no limit':budgetNumber(b)+' tokens';
const BUDGET_ARMS=[['var(--gpu)',''],['var(--ane)','7 4']];
function budgetCurve(s,arms){
  const curves=arms.map(a=>s.curves[a]),limits=[...new Set(s.rows.map(r=>r.budget).filter(b=>b!==null))];
  if(!curves.some(c=>c.length))return '<div class="hx">no curve: neither model solved a task that has every attempt graded</div>';
  const most=1.04*Math.max(...limits,...curves.flat().map(p=>p[0])),x=t=>(56+624*t/most).toFixed(1),y=v=>(216-196*v).toFixed(1);
  const flips=new Set(s.rows.filter(r=>r.sign_flip).map(r=>r.budget));
  return `<svg class="budget-curve" viewBox="0 0 700 262" role="img" aria-label="share of attempts solved within a budget" style="width:100%;max-width:900px;display:block;margin:0 0 14px" font-family="'JetBrains Mono',monospace" font-size="11">
  ${[0,.25,.5,.75,1].map(v=>`<line x1="56" x2="680" y1="${y(v)}" y2="${y(v)}" stroke="var(--edge)"/><text x="48" y="${+y(v)+4}" text-anchor="end" fill="var(--dim)">${100*v}%</text>`).join('')}
  ${limits.map(b=>`<line class="${flips.has(b)?'flip':'budget'}" x1="${x(b)}" x2="${x(b)}" y1="20" y2="216" stroke="${flips.has(b)?'var(--sun-top)':'var(--dim)'}" stroke-dasharray="2 3"/><text x="${x(b)}" y="232" text-anchor="middle" fill="${flips.has(b)?'var(--sun-top)':'var(--dim)'}">${budgetNumber(b)}</text>`).join('')}
  ${curves.map((c,i)=>`<path fill="none" stroke="${BUDGET_ARMS[i][0]}" stroke-width="2.5" stroke-dasharray="${BUDGET_ARMS[i][1]}" d="M${x(0)} ${y(0)}${c.map(([t,v])=>`H${x(t)}V${y(v)}`).join('')}H680"/>`).join('')}
  ${arms.map((a,i)=>`<line x1="${56+312*i}" x2="${84+312*i}" y1="251" y2="251" stroke="${BUDGET_ARMS[i][0]}" stroke-width="2.5" stroke-dasharray="${BUDGET_ARMS[i][1]}"/><text x="${90+312*i}" y="255" fill="var(--text)">${esc(a)}</text>`).join('')}</svg>`}
function budgetSetting(s,arms){
  const costs=Object.entries(s.tokens_per_solved).filter(([,c])=>c);
  return `<h3>${esc(s.setting)}</h3><div class="hx">curve: share of attempts solved, on the complete tasks (every attempt graded in every setting)</div>${budgetCurve(s,arms)}
  ${xTable('attempts solved within a budget',['budget','tasks compared','tasks',...arms,'difference in points','95% interval','sign flip'],s.rows.map(r=>[esc(budgetLimit(r.budget)),esc(r.set),r.tasks,
    (100*r.base).toFixed(1)+'%',(100*r.candidate).toFixed(1)+'%',budgetPoints(r.delta),r.ci95?r.ci95.map(budgetPoints).join(' to '):'one task',r.sign_flip?'SIGN FLIP':'no']),(r,j)=>j===7&&r[7]==='SIGN FLIP'?'hot':'')}
  ${xTable('median tokens of a solved attempt, on the complete tasks',arms,[arms.map(a=>s.median_solved[a]===null?'none solved':budgetNumber(s.median_solved[a]))])}
  ${xTable('mean tokens per solved attempt',['tasks compared','tasks',...arms,'ratio'],costs.map(([set,c])=>[esc(set),c.tasks,budgetNumber(c.base),budgetNumber(c.candidate),c.ratio.toFixed(2)+'x']))}
  ${restView(s,['setting','curves','rows','median_solved','tokens_per_solved'])}`}
RENDER['coreglass/budget-cdf']=r=>{
  const flips=r.findings.filter(f=>f.kind==='sign-flip').length,others=r.findings.length-flips;
  return `<div class="results"><div class="res ${flips?'warn':''}"><b>${flips}</b><span>${flips?'sign flips: the task selection decides who leads':'sign flips at the budgets of this report'}</span></div>
  <div class="res ${others?'warn':''}"><b>${others}</b><span>other findings</span></div></div>
  ${r.findings.map(f=>`<div class="why"><b>${esc(f.kind)}</b> · ${esc(f.setting)} · ${esc(f.detail)}</div>`).join('')}
  <div class="sub">${esc(r.arms[0])} → ${esc(r.arms[1])} · ${esc(r.attempts_per_task)} attempts per task · ${esc(r.prov)}</div>
  ${r.settings.map(s=>budgetSetting(s,r.arms)).join('')}${restView(r,['schema','prov','arms','attempts_per_task','settings','findings','ok'])}`};
"""
