(() => {
  'use strict';
  const data = window.PAST_DATA;
  const byId = id => document.getElementById(id);
  const slider = byId('tree-epoch');
  let task = 'cp26';
  const name = id => id === 'policy-root' ? 'root' : 'p' + Number(id.slice(7));

  // Keep the complete tree in a fixed layout while scrubbing. Only the past is filled.
  function draw() {
    const rounds = data.traces[task].rounds;
    const e = Number(slider.value);
    const selected = rounds[e];
    const root = {id:'policy-root', children:[], depth:0, born:-1};
    const nodes = new Map([[root.id, root]]);
    for (const record of rounds) {
      const parent = nodes.get(record.trainingPolicyId);
      const node = {id:record.nextPolicyId, children:[], depth:parent.depth + 1, born:record.epoch, parent};
      nodes.set(node.id, node);
      parent.children.push(node);
    }
    const all = [...nodes.values()];
    const depth = Math.max(...all.map(n => n.depth));
    const leaves = all.filter(n => !n.children.length).length;
    let leaf = 0;
    function layout(node) {
      node.x = 16 + 486 * node.depth / depth;
      node.children.forEach(layout);
      node.y = node.children.length ? (node.children[0].y + node.children.at(-1).y) / 2 : 9 + 260 * leaf++ / (leaves - 1);
    }
    layout(root);
    const child = nodes.get(selected.nextPolicyId);
    const path = new Set();
    for (let n=child; n; n=n.parent) path.add(n);
    const svg = byId('tree-art');
    svg.replaceChildren();
    function add(tag, attrs) {
      const el = document.createElementNS('http://www.w3.org/2000/svg', tag);
      for (const [key,value] of Object.entries(attrs)) el.setAttribute(key,value);
      svg.append(el);
      return el;
    }
    for (const n of all.slice(1).sort((a,b)=>Number(path.has(a))-Number(path.has(b)))) {
      const p = n.parent, x = (p.x+n.x)/2;
      add('path', {d:`M${p.x},${p.y} C${x},${p.y} ${x},${n.y} ${n.x},${n.y}`,fill:'none',
        stroke:n===child?'#c85c49':path.has(n)?'#157563':n.born>e?'#dae5e0':'#87afa4', 'stroke-width':path.has(n)?3:1.4});
    }
    for (const n of all) {
      const active = n===child || n===child.parent;
      const color = n===child?'#c85c49':path.has(n)?'#116454':n.born>e?'#dae5e0':'#74a698';
      if (active) add('circle',{cx:n.x,cy:n.y,r:12,fill:color,opacity:0.16});
      const point = add('circle',{cx:n.x,cy:n.y,r:active?6:path.has(n)?4:3,fill:color,stroke:'#fff','stroke-width':1});
      const title = document.createElementNS(svg.namespaceURI,'title');
      title.textContent = n===root?'Initial policy':`E${n.born}: ${name(n.parent.id)} → ${name(n.id)}`;
      point.append(title);
    }
    byId('round-num').textContent = `E${e}`;
    const mode = selected.trainingMode === 'historical' ? 'restored' : 'continued from';
    const samples = selected.fresh.evaluated ? `${selected.fresh.evaluated} fresh candidates` : 'the direct batch';
    const parentName = child.parent === root ? 'the root' : name(child.parent.id);
    byId('tree-caption').textContent = `PAST ${mode} ${parentName} and trained ${name(child.id)} with ${samples}. ${e===49?'All 50 updates are shown.':'Faint branches appear later.'}`;
    for (const btn of byId('tree-tasks').children) btn.setAttribute('aria-pressed',String(task===btn.value));
  }
  for (const t of data.tasks) {
    const button = document.createElement('button');
    button.textContent = t.label;
    button.value = t.id;
    button.onclick = () => { task=t.id; draw(); };
    byId('tree-tasks').append(button);
  }
  slider.oninput = draw;
  draw();

  function save(filename, type, text) {
    const a=document.createElement('a');
    a.href=URL.createObjectURL(new Blob([text],{type}));
    a.download=filename;
    a.click();
    setTimeout(()=>URL.revokeObjectURL(a.href),1500);
  }
  const tables = {
    curves: [['task','direction','method','epoch','actual_rollouts','frontier']],
    rounds: [['task','direction','epoch','evaluated_policy','training_parent','child','direct_count','fresh_count','retained_frontier']],
    seeds: [['task','direction','sampling_seed_lane','updates','current_only','progress_ema','oriented_gain']]
  };
  for (const {id,direction,methods} of data.tasks) {
    for (const m of methods) for (const p of m.points) tables.curves.push([id,direction,m.title,p.e,p.b,p.y]);
    for (const r of data.traces[id].rounds) tables.rounds.push([id,direction,r.epoch,r.evaluationPolicyId,r.trainingPolicyId,r.nextPolicyId,r.direct.evaluated,r.fresh.evaluated,r.frontier.score]);
    for (const s of data.replication[id].lanes) tables.seeds.push([id,direction,s.lane,50,s.currentOnly,s.progressEMA,s.difference]);
  }
  for (const btn of document.querySelectorAll('[data-export]')) btn.onclick = () => {
    const key=btn.dataset.export;
    const csv=tables[key].map(row=>row.map(cell=>'"'+String(cell).replaceAll('"','""')+'"').join(',')).join('\r\n');
    save(`past-${key}.csv`,'text/csv;charset=utf-8','\uFEFF'+csv+'\r\n');
  };
  byId('save-bib').onclick = () => save('past.bib','text/plain',byId('bibtex').textContent+'\n');
})();
