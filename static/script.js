const form = document.getElementById("entry");
if (form) {
  const context = JSON.parse(document.getElementById("context").textContent);
  const byRaw = new Map(context.stages.map(s => [s.raw, s]));
  const output = document.getElementById("results");
  const origin = document.getElementById("origin");
  const submit = form.querySelector("[type=submit]");
  let revision = 0;
  let selected = null;
  let lastDraw = null;
  function clear(keepSample = false) {
    revision++;
    output.replaceChildren();
    if (!keepSample) {
      selected = null;
      origin.textContent = "";
    }
    submit.disabled = false;
  }
  form.addEventListener("input", event => clear(event.target.name === "model"));
  form.addEventListener("reset", () => clear());
  document.getElementById("sample")?.addEventListener("click", () => {
    clear();
    const filter = Number(document.querySelector("#sample-filter").value);
    const eligible = context.samples.filter(s => !filter || s.label === filter);
    const pool = eligible.length > 1 ? eligible.filter(s => s.id !== lastDraw) : eligible;
    if (!pool.length) return;
    selected = pool[Math.floor(Math.random() * pool.length)];
    lastDraw = selected.id;
    for (const [key, value] of Object.entries(selected.features)) form.elements[key].value = value;
    origin.textContent = "HCV Egyptian Patients · dòng CSV " + selected.id + " · nhãn thật: " + byRaw.get(selected.label).vi;
  });
  function add(parent, tag, value) {
    const el = document.createElement(tag);
    el.textContent = value;
    parent.append(el);
    return el;
  }
  form.onsubmit = async event => {
    event.preventDefault();
    const current = ++revision;
    output.textContent = "Đang tính điểm…";
    submit.disabled = true;
    const features = Object.fromEntries(new FormData(form));
    const model = features.model;
    delete features.model;
    for (const key in features) features[key] = Number(features[key]);
    try {
      const response = await fetch("/api/predict", {method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({features,model})});
      const data = await response.json();
      if (current !== revision) return;
      if (!response.ok) throw new Error(data.error || "Không thể dự đoán.");
      output.replaceChildren();
      if (data.outside_train.length) add(output,"p","Ngoài khoảng quan sát của tập train: " + data.outside_train.join(", "));
      for (const row of data.results || [data]) {
        const card = add(output,"article","");
        add(card,"h2",context.names[row.model]);
        add(card,"strong","Nhóm dự đoán: " + row.label_text);
        if (selected && Object.keys(features).every(k => features[k] === selected.features[k])) {
          add(card,"p",(row.label === selected.label ? "Đúng" : "Sai") + " so với nhãn thực tế: " + byRaw.get(selected.label).vi).className = "sample-verdict";
        }
        add(card,"p",row.score_type === "sigmoid_ovr" ? "Điểm sigmoid độc lập của từng lớp" : "Tỷ lệ phiếu theo lớp");
        row.scores.forEach((score,i) => {
          const line = add(card,"div","");
          line.className = "pair";
          add(line,"span",context.stages[i].vi + " · " + score.toFixed(3));
          const bar = add(line,"progress","");
          bar.style.accentColor = context.stages[i].color;
          bar.max = 1; bar.value = score; bar.setAttribute("aria-label",context.stages[i].vi);
        });
      }
    } catch (err) {
      if (current === revision) output.textContent = err.message;
    } finally {
      if (current === revision) submit.disabled = false;
    }
  };
}
