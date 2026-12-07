const start = document.querySelector("#train-start");
const select = document.querySelector("#train-model");
const panel = document.querySelector("#train-display");
const loading = document.querySelector("#train-loading");
const questions = {knn:"Ba mẫu gần nhất bỏ phiếu cho nhóm nào?", logistic_regression:"Sai số thay đổi thế nào khi mô hình cập nhật trọng số?", random_forest:"Từ một lần chia nhánh, cả rừng đưa ra kết quả ra sao?"};
const statusText = document.querySelector("#train-status");
const note = document.querySelector("#train-note");
const source = document.querySelector("#train-code");
const canvas = document.querySelector("#train-chart");
const ctx = canvas.getContext("2d");
const colors = ["#32699a","#ba751c","#92568a","#22765b"];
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
function line(x,y,u,v,color="#798e91") {
  ctx.strokeStyle=color;ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(u,v);ctx.stroke();
}
function dot(x,y,r,color) {
  ctx.fillStyle=color;ctx.beginPath();ctx.arc(x,y,r,0,2*Math.PI);ctx.fill();
}
function text(x,y,value) {
  ctx.fillStyle="#173a40";ctx.font="17px sans-serif";ctx.textAlign="center";ctx.fillText(value,x,y);
}
function highlight(index,msg) {
  [...source.children].forEach((el,i)=>el.classList.toggle("active",index===i));
  statusText.textContent=msg;
}
function drawKnn(data,t) {
  const n=data.neighbors, target=n[data.k-1].distance;
  const scale=112/Math.max(n.at(-1).distance,0.001);
  const radius=target*Math.min(1,Math.max(0,(t-.15)/.55));
  const active=t<.15?0:t<.45?1:t<.75?2:t<.88?3:4;
  ctx.strokeStyle="#418383";ctx.setLineDash([5,4]);ctx.beginPath();
  ctx.arc(350,142,radius*scale,0,Math.PI*2);ctx.stroke();ctx.setLineDash([]);
  n.forEach((v,i)=>{
    const angle=2.4*i, x=350+scale*v.distance*Math.cos(angle), y=142+scale*v.distance*Math.sin(angle);
    if(i<data.k && v.distance<=radius && active>=1)line(350,142,x,y);
    dot(x,y,8,colors[v.label]);
  });
  dot(350,142,5,"#162b30");
  data.labels.forEach((label,i)=>{dot(40+i*175,278,7,colors[i]);text(104+i*175,284,label);});
  const count=n.slice(0,data.k).filter(v=>v.distance<=radius).length;
  highlight(active,t===1?"Kết thúc bỏ phiếu · "+data.labels[data.knn_scores.indexOf(Math.max(...data.knn_scores))]:
    "Mẫu test ID "+data.sample+" · đã tìm thấy "+count+"/"+data.k+" láng giềng");
  note.textContent="Hiển thị 12 láng giềng gần nhất. Bán kính là khoảng cách Euclid thật trong 12 chiều; góc đặt điểm chỉ để dễ nhìn.";
}
function drawLoss(data,t,stop) {
  const progress=Math.max(0,(t-.13)/.87);
  const epoch=Math.min(stop,Math.floor(progress*stop));
  const x=i=>70+(i/(stop-1))*630, y=v=>245-200*v/data.loss[0];
  line(70,40,70,245);line(70,245,705,245);
  text(40,25,"Sai số");text(36,50,data.loss[0].toFixed(2));text(40,246,"0");
  text(72,272,"1");text(692,272,stop);text(385,275,"Vòng lặp");
  ctx.beginPath();ctx.strokeStyle="#198465";
  for(let i=0;i<epoch;i++){if(i===0)ctx.moveTo(x(i),y(data.loss[i]));else ctx.lineTo(x(i),y(data.loss[i]));}ctx.stroke();
  if(epoch)dot(x(epoch-1),y(data.loss[epoch-1]),5,"#198465");
  highlight(!progress?0:t===1?5:1+Math.floor(progress*20)%5,
    epoch?"Vòng "+epoch+" · loss "+data.loss[epoch-1].toFixed(5)+(t===1?(data.converged?" · đạt tiêu chí hội tụ":" · hết số vòng"):""):"Khởi tạo trọng số và bias");
  note.textContent="Đường đi xuống nghĩa là sai số huấn luyện giảm. Dừng khi sai số thay đổi dưới 0,0001 trong 10 vòng liên tiếp.";
}
function drawForest(data,t) {
  function branch(node,x,y,dx,depth) {
    dot(x,y,8,node.children?"#4480aa":"#478777");text(x,y-12,node.text);
    if(node.children && t>=(depth+1)*.13) node.children.forEach((child,i)=>{
      const next=x+(i?dx:-dx);
      line(x,y+8,next,y+45);branch(child,next,y+60,dx/2,depth+1);
    });
  }
  branch(data.tree,365,40,167,0);
  const count=Math.min(data.votes.length,Math.floor(Math.max(0,(t-.36)/.54)*data.votes.length));
  for(let i=0;i<count;i++){
    const x=42+(i%50)*13.5,y=196+Math.floor(i/50)*15;
    dot(x,y,4.8,t>=.9?colors[data.votes[i]]:"#4c8494");
  }
  text(370,248,count+" / "+data.votes.length+" cây");
  const votes=data.labels.map((_,i)=>data.votes.filter(v=>v===i).length);
  if(t>=.9)text(370,279,data.labels.map((label,i)=>label+" "+votes[i]).join("   ·   "));
  highlight(t<.13?0:t<.26?1:t<.36?2:t<.9?3:4,
    t<.36?"Cây đầu tiên · tách các nhánh theo ngưỡng Gini":t<.9?"Thêm từng cây vào rừng":"Tổng hợp phiếu của rừng cho mẫu test ID "+data.sample);
  note.textContent="Ba tầng đầu của cây số 1, ngưỡng theo dữ liệu chuẩn hóa. Nhánh trái ≤ ngưỡng, nhánh phải > ngưỡng. Mỗi chấm bên dưới là một cây thật.";
}
let generation=0,frame=0;
select.onchange=()=>{
  document.querySelector("#train-question").textContent=questions[select.value];
  loading.textContent="";generation++;cancelAnimationFrame(frame);panel.hidden=true;start.disabled=false;statusText.textContent="";
};
start.onclick=async()=>{
  const token=++generation;
  panel.hidden=true;start.disabled=true;loading.textContent="Đang đọc CSV, tiền xử lý và huấn luyện trên tập Train…";
  try{
    const response=await fetch("/api/training?model="+encodeURIComponent(select.value), {method:"POST"});if(!response.ok)throw Error();
    const data=await response.json();if(token!==generation)return;
    data.labels = JSON.parse(document.querySelector("#group-names").textContent);
    const model=select.value, stop=data.loss?.length;
    source.replaceChildren(...snippets[model].map(line=>{const el=document.createElement("code");el.textContent=line;return el;}));
    const title={knn:"Tìm k láng giềng gần nhất",logistic_regression:"Sai số qua từng vòng học",random_forest:"Từ một cây đến cả rừng"}[model];
    document.querySelector("#chart-title").textContent=title;canvas.setAttribute("aria-label",title);
    loading.textContent="";panel.hidden=false;
    showTrainingPoints(data,model);
    document.querySelector("#train-data").textContent="Từ "+data.train+" mẫu huấn luyện ban đầu, thuật toán dùng "+data.fit_size+" dòng sau xử lý.";
    const begin=performance.now();
    let previous=-100;
    function animate(now){
      if(token!==generation)return;
      const t=Math.min(1,(now-begin)/10000);
      if(now-previous>=50 || t===1){
        previous=now;ctx.clearRect(0,0,canvas.width,canvas.height);
        if(model==="knn")drawKnn(data,t);else if(model==="logistic_regression")drawLoss(data,t,stop);else drawForest(data,t);
      }
      if(t<1)frame=requestAnimationFrame(animate);else start.disabled=false;
    }
    frame=requestAnimationFrame(animate);
  } catch {if(token===generation){loading.textContent="Không chạy được huấn luyện. Hãy thử lại.";start.disabled=false;}}
};
