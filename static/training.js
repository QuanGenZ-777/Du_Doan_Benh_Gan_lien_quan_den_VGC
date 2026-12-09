const start = document.querySelector("#train-start");
const select = document.querySelector("#train-model");
const panel = document.querySelector("#train-display");
const loading = document.querySelector("#train-loading");
const questions = {knn:"Các mẫu gần nhất bỏ phiếu cho nhóm nào?", logistic_regression:"Sai số thay đổi thế nào khi mô hình cập nhật trọng số?", random_forest:"Từ một lần chia nhánh, cả rừng đưa ra kết quả ra sao?"};
const statusText = document.querySelector("#train-status");
const source = document.querySelector("#train-code");
const canvas = document.querySelector("#train-chart");

const stages = JSON.parse(document.querySelector("#stage-config").textContent);
const colors = stages.map(s => s.color);
const snippets = {
  knn:["self.X, self.y = self.training_data(X, y)",
       "distance = np.linalg.norm(self.X - row, axis=1)",
       'nearest = np.argsort(distance, kind="stable")[:self.k]',
       "weights = (d == 0).astype(float) if np.any(d == 0) else 1 / d",
       "votes = np.bincount(self.y[nearest], weights, minlength=4)"],
  logistic_regression:["self.w, self.b = np.zeros((self.width, 4)), np.zeros(4)",
       "p = self.sigmoid(X @ self.w + self.b)",
       "self.loss.append(float((weights @ bce).sum() + self.l2*(self.w**2).sum()/2))",
       "error = weights[:, None] * (p - target)",
       "self.w -= self.rate * (X.T @ error + self.l2*self.w)",
       "self.b -= self.rate * error.sum(axis=0)"],
  random_forest:["sample = rng.choice(len(y), len(y), replace=True, p=prob)",
       "i = np.argmax(np.where(valid, gain, -np.inf))",
       "mask = X[:, j] <= threshold",
       "self.trees.append(self.grow(X[sample], y[sample], 0, rng))",
       "votes = [[self.tree_vote(tree, row) for tree in self.trees] for row in self.inputs(X)]"]
};
function highlight(index,msg) {
  [...source.children].forEach((el,i)=>el.classList.toggle("active",index===i));
  statusText.textContent=msg;
}
const number = (value, digits = 3) => value.toLocaleString("vi-VN", {
  minimumFractionDigits: digits, maximumFractionDigits: digits
});
const sum = values => values.reduce((total, value) => total + value, 0);
const best = values => values.indexOf(Math.max(...values));

function knnSteps(data) {
  const nearest = data.neighbors.slice(0, data.k);
  const exact = nearest.some(n => n.distance === 0);
  const weight = n => !data.weighted ? 1 : exact ? Number(n.distance === 0) : 1 / n.distance;
  const distances = data.neighbors.map(n => [n.id,data.labels[n.label],number(n.distance)]);
  return [
    {title:"Lưu các mẫu huấn luyện", code:0, body:"KNN lưu đặc trưng đã chuẩn hóa và nhãn của "+data.fit_size+" dòng huấn luyện gốc. Mẫu test chỉ được đưa vào ở bước kế tiếp.",
      columns:["Nhóm","Số mẫu train gốc"], rows:data.labels.map((label,i)=>[label,data.counts[i]]),
      draw:()=>plotSamples(data)},
    {title:"Tính khoảng cách Euclid",code:1,body:"Với mẫu test ID "+data.sample+", tính d = √Σ(xⱼ − uⱼ)² tới từng dòng đã lưu. Bảng hiển thị 12 dòng gần nhất theo khoảng cách tăng dần.",
      columns:["ID train","Nhãn thật","Khoảng cách d"],rows:distances,draw:()=>plotNeighbors(data,false)},
    {title:"Chọn "+data.k+" láng giềng",code:2,body:"Giữ "+data.k+" dòng đầu sau khi sắp xếp. Trên hình, bán kính là khoảng cách thật, còn góc đặt điểm chỉ giúp tách các điểm để dễ nhìn.",
      columns:["ID train","Nhãn thật","Khoảng cách d"],rows:distances.slice(0,data.k),draw:()=>plotNeighbors(data,true)},
    {title:"Tính trọng số từng phiếu",code:3,body:!data.weighted?"Cấu hình được chọn bỏ phiếu đều: mỗi láng giềng góp một phiếu.":exact?"Có khoảng cách bằng 0 nên chỉ những láng giềng trùng mẫu được bỏ phiếu.":"Mỗi láng giềng góp 1/d cho nhãn của nó. Mẫu càng gần thì trọng số càng lớn.",
      columns:["ID train","Nhãn","Trọng số"],rows:nearest.map(n=>[n.id,data.labels[n.label],number(weight(n))]),draw:()=>plotBars("Mỗi láng giềng góp bao nhiêu?",nearest.map(n=>"#"+n.id),nearest.map(weight),nearest.map(n=>colors[n.label]),"Độ dài thanh biểu thị trọng số của từng láng giềng.",undefined,3)},
    {title:"Cộng phiếu và chọn nhãn",code:4,body:"Chia tổng trọng số của mỗi lớp cho tổng mọi trọng số. Mẫu "+data.sample+" được xếp vào nhóm "+data.labels[best(data.knn_scores)]+".",
      columns:["Lớp","Tổng trọng số","Tỷ lệ phiếu"],rows:data.labels.map((label,i)=>[label,number(sum(nearest.filter(n=>n.label===i).map(weight))),number(data.knn_scores[i])]),draw:()=>plotBars("Tỷ lệ phiếu sau khi cộng",data.labels,data.knn_scores.map(v=>100*v),colors,"Mẫu #"+data.sample+" → "+data.labels[best(data.knn_scores)],100,1,"%")}
  ];
}

function logisticSteps(data) {
  const columns=["Bộ phân loại","Trọng số AST","Hệ số chặn b","Điểm mẫu #"+data.example_id];
  const steps=[{title:"Khởi tạo bốn bộ phân loại",code:0,
    body:"Mỗi bộ học cách phân biệt một lớp với ba lớp còn lại. W và b bắt đầu bằng 0 nên cả bốn điểm sigmoid đều bằng 0,5. Mẫu train #"+data.example_id+" có nhãn thật là "+data.labels[data.example_label]+".",
    columns,rows:data.labels.map(label=>[label,"0","0","0,500"]),draw:()=>plotLogistic(data,0,[0.5,0.5,0.5,0.5])},
    {title:"Tính sai số trước lần cập nhật đầu tiên",code:3,
      body:"Ở vòng 1, điểm sigmoid p bằng 0,5 cho mỗi lớp. Nhãn nhị phân t bằng 1 ở lớp thật của mẫu. Hiệu p − t của từng dòng góp vào gradient trên toàn tập. Loss trước lần cập nhật đầu là "+number(data.loss[0],5)+".",
      columns:["Bộ phân loại","Nhãn t","Điểm p","Sai số p − t"],
      rows:data.labels.map((label,i)=>[label,Number(i===data.example_label),"0,500",number(0.5-Number(i===data.example_label))]),draw:()=>plotLogistic(data,1,[0.5,0.5,0.5,0.5],true)}];
  for(const snapshot of data.checkpoints){
    const epoch=snapshot.epoch, last=epoch===data.loss.length;
    steps.push({title:"Sau vòng cập nhật "+epoch,code:4,
      body:"Mất mát trước cập nhật: "+number(data.loss[epoch-1],5)+". Bảng ghi trọng số, hệ số chặn và điểm sigmoid sau cập nhật. "+
        (last?(data.converged?"Demo dừng sau 10 vòng liên tiếp có mức thay đổi loss dưới 0,0001.":"Đã chạy hết số vòng cấu hình.")+" Mẫu được xếp vào nhóm "+data.labels[best(snapshot.scores)]+".":"Tốc độ học "+number(data.rate,1)+", hệ số phạt L2 "+number(data.l2)+"."),
      columns,rows:data.labels.map((label,i)=>[label,number(snapshot.ast[i],4),number(snapshot.bias[i],4),number(snapshot.scores[i],4)]),draw:()=>plotLogistic(data,epoch,snapshot.scores)});
  }
  return steps;
}

function forestSteps(data) {
  const root=data.root;
  const counts=root.left_counts.map((n,i)=>n+root.right_counts[i]);
  const gini=a=>1-sum(a.map(n=>(n/sum(a))**2));
  const splitGini=(sum(root.left_counts)*gini(root.left_counts)+sum(root.right_counts)*gini(root.right_counts))/sum(counts);
  const steps=[{title:"Lấy mẫu có hoàn lại cho cây đầu tiên",code:0,
    body:"Cây đầu tiên học từ "+sum(counts)+" lượt rút. Mỗi dòng huấn luyện có cùng xác suất được rút. Cột cuối cho biết số lượt thực tế, gồm cả các dòng lặp.",
    columns:["Nhóm","Mẫu train gốc","Lượt rút của cây 1"],rows:data.labels.map((l,i)=>[l,data.counts[i],counts[i]]),
    draw:()=>plotBootstrap(data,counts)},
    {title:"Chọn ngưỡng chia ở gốc",code:1,body:"Trong các biến và ngưỡng đã thử ở gốc, cây chọn "+data.tree.text+" (thang chuẩn hóa). Gini trước chia là "+number(gini(counts))+", Gini trung bình có trọng số sau chia là "+number(splitGini)+".",
      columns:["Nhóm","Lượt bên trái","Lượt bên phải"],rows:data.labels.map((l,i)=>[l,root.left_counts[i],root.right_counts[i]]),draw:()=>plotSplit(data)},
    {title:"Theo nhánh của cây đầu tiên",code:2,body:"Với mẫu test ID "+data.sample+", "+root.feature+" chuẩn hóa bằng "+number(root.query_value)+". Mẫu đi sang "+(root.query_value<=root.threshold?"trái":"phải")+" ở gốc. Sau khi đi hết đường đến lá, cây này chọn "+data.labels[data.votes[0]]+".",
      columns:["Biến ở gốc","Ngưỡng","Giá trị của mẫu"],rows:[[root.feature,number(root.threshold,4),number(root.query_value,4)]],draw:()=>plotPath(data)}];
  for(const n of [...new Set([1,Math.ceil(data.votes.length/2),data.votes.length])]){
    const votes=data.votes.slice(0,n), totals=data.labels.map((_,i)=>votes.filter(v=>v===i).length);
    steps.push({title:"Tổng hợp "+n+"/"+data.votes.length+" phiếu",code:4,body:"Mỗi cây góp một phiếu cho lớp nó chọn. "+(n===data.votes.length?"Kết quả cuối: ":"Lớp đang dẫn đầu: ")+data.labels[best(totals)]+".",
      columns:["Nhóm","Số cây chọn","Tỷ lệ phiếu"],rows:data.labels.map((l,i)=>[l,totals[i],number(totals[i]/n)]),
      draw:()=>plotVotes(data,votes,totals)});
  }
  return steps;
}

const previous=document.querySelector("#step-prev"), next=document.querySelector("#step-next");
const play=document.querySelector("#step-play"), reset=document.querySelector("#step-reset");
let steps=[], current=0, timer=null, generation=0;
function stopPlayback(){
  clearInterval(timer);timer=null;play.textContent="Tự chạy";
}
function tableRow(values,tag){
  const row=document.createElement("tr");
  for(const value of values){const cell=document.createElement(tag);cell.textContent=value;row.append(cell);}
  return row;
}
function renderStep(){
  const step=steps[current];
  if(current===steps.length-1)stopPlayback();
  previous.disabled=current===0;next.disabled=current===steps.length-1;
  document.querySelector("#step-position").textContent="Bước "+(current+1)+" / "+steps.length;
  highlight(step.code,step.title);
  canvas.replaceChildren();step.draw();
  canvas.setAttribute("aria-label",step.title+". "+step.body);
  document.querySelector("#step-heading").textContent="Bảng tính";
  document.querySelector("#step-explanation").textContent=step.body;
  document.querySelector("#step-columns").replaceChildren(tableRow(step.columns,"th"));
  document.querySelector("#step-values").replaceChildren(...step.rows.map(row=>tableRow(row,"td")));
}
previous.onclick=()=>{stopPlayback();current--;renderStep();};
next.onclick=()=>{stopPlayback();current++;renderStep();};
reset.onclick=()=>{stopPlayback();current=0;renderStep();};
play.onclick=()=>{
  if(timer!==null){stopPlayback();return;}
  if(current===steps.length-1){current=0;renderStep();}
  play.textContent="Tạm dừng";
  timer=setInterval(()=>{current++;renderStep();},2400);
};
select.onchange=()=>{
  stopPlayback();generation++;
  document.querySelector("#train-question").textContent=questions[select.value];
  loading.textContent="";panel.hidden=true;start.disabled=false;
};
start.onclick=async()=>{
  stopPlayback();
  const token=++generation, model=select.value;
  panel.hidden=true;start.disabled=true;loading.textContent="Đang huấn luyện trên dữ liệu HCV…";
  try{
    const response=await fetch("/api/training?model="+encodeURIComponent(model),{method:"POST"});
    if(!response.ok)throw Error();
    const data=await response.json();if(token!==generation)return;
    data.labels=stages.map(s => s.short);
    steps={knn:knnSteps,logistic_regression:logisticSteps,random_forest:forestSteps}[model](data);
    current=0;
    const lines=snippets[model].slice();
    if(model==="knn" && !data.weighted)lines[3]="weights = np.ones(len(d))";
    source.replaceChildren(...lines.map(line=>{const el=document.createElement("code");el.textContent=line;return el;}));
    document.querySelector("#chart-title").textContent=select.selectedOptions[0].text;
    showTrainingPoints(data,model);
    document.querySelector("#plot-key").replaceChildren(...data.labels.map((label,i)=>{
      const el=document.createElement("span");el.style.setProperty("--class-color",colors[i]);el.textContent=label;return el;
    }));
    document.querySelector("#train-data").textContent="Kết quả sau huấn luyện · "+data.train+" mẫu gốc · "+data.fit_size+" dòng dùng để học.";
    renderStep();panel.hidden=false;loading.textContent="";
  }catch{if(token===generation)loading.textContent="Không chạy được huấn luyện. Hãy thử lại.";}
  finally{if(token===generation)start.disabled=false;}
};
