/* Each drawing uses the current step's observations from the Flask training run. */
function mark(tag, attrs, value) {
  const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [name, val] of Object.entries(attrs)) el.setAttribute(name, val);
  if (value !== undefined) el.textContent = value;
  canvas.append(el);
  return el;
}
function labelAt(x, y, value, anchor="start", size=14, bold=false) {
  return mark("text",{x,y,"text-anchor":anchor,"font-size":size,"font-weight":bold?650:400,fill:"#203b42"},value);
}
function stroke(x1,y1,x2,y2,color="#c4d4cf",width=1) {
  return mark("line",{x1,y1,x2,y2,stroke:color,"stroke-width":width});
}
function spot(x,y,r,fill) {return mark("circle",{cx:x,cy:y,r,fill});}
function titlePlot(title,caption) {
  labelAt(18,28,title,"start",19,true);
  document.querySelector("#plot-caption").textContent=caption;
}
function bar(x,y,w,h,color) {return mark("rect",{x,y,width:w,height:h,rx:3,fill:color});}

function plotSamples(data) {
  titlePlot("Các mẫu trong tập huấn luyện","Mỗi chấm là một mẫu huấn luyện gốc. Hai trục là ALT và AST đã chuẩn hóa; KNN dùng đủ "+data.dimension+" biến để tính khoảng cách.");
  const extent=key=>[Math.min(...data.points.map(p=>p[key])),Math.max(...data.points.map(p=>p[key]))];
  const [xmin,xmax]=extent("alt"), [ymin,ymax]=extent("ast");
  const x=v=>57+(v-xmin)*383/(xmax-xmin||1), y=v=>249-(v-ymin)*178/(ymax-ymin||1);
  for(let i=0;i<=4;i++){
    const a=xmin+(xmax-xmin)*i/4,b=ymin+(ymax-ymin)*i/4;
    stroke(x(a),65,x(a),252);stroke(55,y(b),444,y(b));
    labelAt(x(a),270,number(a,1),"middle",12);labelAt(49,y(b)+4,number(b,1),"end",12);
  }
  labelAt(17,57,"AST tuần 1 (z)");labelAt(251,295,"ALT tuần 1 (z)","middle");
  data.points.forEach(p=>spot(x(p.alt),y(p.ast),3.7,colors[p.label]).setAttribute("opacity",".72"));
}
function plotNeighbors(data,selected) {
  titlePlot(selected?"Giữ lại "+data.k+" điểm gần tâm nhất":"Đo khoảng cách từ mẫu cần dự đoán",
    "Hình phóng to 12 láng giềng gần nhất. Bán kính theo khoảng cách Euclid trong "+data.dimension+" chiều; góc đặt điểm chỉ để dễ quan sát.");
  const cx=154,cy=165,scale=98/Math.max(data.neighbors.at(-1).distance,.001);
  const list=data.neighbors.slice(0,data.k);
  const ring=mark("circle",{cx,cy,r:scale*list.at(-1).distance,fill:selected?"#e6f1ef":"none",stroke:"#789b93","stroke-dasharray":"4 4"});
  if (!selected) ring.remove();
  data.neighbors.forEach((n,i)=>{
    const a=i*2.4-.6,x=cx+Math.cos(a)*scale*n.distance,y=cy+Math.sin(a)*scale*n.distance;
    const active=selected?i<data.k:i===0;
    if(active)stroke(cx,cy,x,y,"#32685e",2);
    spot(x,y,active?7:5,colors[n.label]).setAttribute("opacity",active?1:.5);
    if(active && i<4)labelAt(x,y-10,"#"+n.id,"middle",13,true);
  });
  mark("path",{d:"M154 157l8 8-8 8-8-8z",fill:"#1c343d",stroke:"white","stroke-width":1.5});
  labelAt(280,92,"◆ Mẫu test #"+data.sample,"start",16,true);
  labelAt(280,123,selected?"Bốn ID đầu trong bảng":"Gần nhất","start",14);
  (selected?list.slice(0,4):list.slice(0,1)).forEach((n,i)=>{spot(286,151+30*i,5,colors[n.label]);labelAt(298,156+30*i,"#"+n.id+"   d = "+number(n.distance));});
}
function plotBars(title,labels,values,palette,caption,maxValue,digits,suffix=""){
  titlePlot(title,caption);
  const limit=maxValue||Math.max(...values,0.001);
  values.forEach((v,i)=>{
    const y=49+i*Math.min(54,230/values.length);
    labelAt(17,y+17,labels[i]);bar(134,y,235,20,"#e8efed");bar(134,y,235*v/limit,20,palette[i]);
    labelAt(455,y+17,number(v,digits)+suffix,"end",15,true);
  });
}
function plotLogistic(data,epoch,scores,targets=false) {
  titlePlot("Bốn điểm cho mẫu #"+data.example_id,targets?"Vạch đen chỉ đích cần học: lớp thật có đích 1, ba lớp kia có đích 0.":"Các thanh dùng cùng thang 0–1. Đường phía dưới ghi loss trên toàn tập học trước mỗi lần cập nhật.");
  labelAt(16,52,"Nhãn thật: "+data.labels[data.example_label]);
  scores.forEach((p,i)=>{
    const y=70+i*31;
    labelAt(16,y+13,data.labels[i]);bar(138,y,238,14,"#e7eeec");bar(138,y,238*p,14,colors[i]);
    labelAt(451,y+13,number(p),"end",14,true);
    if(targets){const x=138+238*Number(i===data.example_label);stroke(x,y-3,x,y+18,"#193839",3);}
  });
  const loss=data.loss;
  labelAt(16,212,epoch?"Loss trước cập nhật "+epoch+"  ·  "+number(loss[epoch-1],4):"Loss qua các vòng học","start",15,true);
  const x=i=>56+374*i/Math.max(loss.length-1,1), y=v=>277-47*v/loss[0];
  stroke(56,225,56,277);stroke(56,277,430,277);
  labelAt(48,235,number(loss[0],1),"end",11);labelAt(48,279,"0","end",11);
  labelAt(56,296,"1","middle",11);labelAt(430,296,loss.length,"middle",11);labelAt(245,296,"Vòng học","middle",12);
  if(epoch){
    mark("polyline",{points:loss.slice(0,epoch).map((v,i)=>x(i)+","+y(v)).join(" "),fill:"none",stroke:"#137e62","stroke-width":2.5});
    spot(x(epoch-1),y(loss[epoch-1]),4,"#137e62");
  }
}
function plotBootstrap(data,counts) {
  titlePlot("Từ tập gốc đến mẫu của cây 1","Hai cột dùng cùng thang đo. Một mẫu có thể xuất hiện nhiều lần trong các lượt rút của cây.");
  labelAt(128,65,"Tập huấn luyện","start",14,true);labelAt(310,65,"Lượt rút","start",14,true);
  const max=Math.max(...data.counts,...counts);
  counts.forEach((n,i)=>{
    const y=90+i*48;
    labelAt(16,y+14,data.labels[i]);[data.counts[i],n].forEach((v,j)=>{
      const x=128+j*182;bar(x,y,100,15,"#e7eeec");bar(x,y,100*v/max,15,colors[i]);labelAt(x+107,y+13,v);
    });
  });
}
function plotSplit(data) {
  const r=data.root;
  titlePlot("Cây 1 tách các lượt rút ở nút gốc","Hai thanh màu cho biết thành phần lớp ở từng nhánh. Mỗi thanh biểu diễn 100% số lượt rút của nhánh đó.");
  labelAt(240,81,r.feature+" ≤ "+number(r.threshold,3)+" ?","middle",19,true);
  [r.left_counts,r.right_counts].forEach((counts,i)=>{
    const cx=124+i*233,total=sum(counts);
    stroke(240,89,cx,145,"#738f86",2);
    labelAt(cx,171,i?"Phải · lớn hơn":"Trái · nhỏ hơn hoặc bằng","middle",14,true);
    labelAt(cx,199,total+" lượt rút","middle",17);
    let x=cx-88;
    counts.forEach((n,c)=>{const width=176*n/total;mark("rect",{x,y:217,width,height:22,fill:colors[c]});x+=width;});
  });
}
function plotPath(data) {
  titlePlot("Đường đi của mẫu #"+data.sample,"Đọc từ trên xuống. Mỗi dòng dùng giá trị đã chuẩn hóa của chính mẫu này tại một nút trên đường đến lá.");
  const path=data.query_path;
  const gap=Math.min(42,204/Math.max(1,path.length));
  path.forEach((node,i)=>{
    const y=58+i*gap;
    stroke(36,y+7,36,y+gap,"#7a9e91",2);spot(36,y,8,"#276c59");
    labelAt(56,y+5,node.feature+" = "+number(node.value)+"   "+(node.left?"≤":">")+"   "+number(node.threshold));
    labelAt(449,y+5,node.left?"Sang trái":"Sang phải","end",14,true);
  });
  const y=59+path.length*gap;
  spot(36,y,9,colors[data.votes[0]]);labelAt(56,y+6,"Lá → "+data.labels[data.votes[0]],"start",17,true);
}
function plotVotes(data,votes,totals) {
  titlePlot("Mỗi cây góp một phiếu","Mỗi chấm có màu là một cây đã được tính. Các thanh bên phải cộng phiếu theo cùng màu lớp.");
  labelAt(16,61,votes.length+" / "+data.votes.length+" cây","start",15,true);
  for(let i=0;i<data.votes.length;i++)spot(24+i%10*17,85+Math.floor(i/10)*17,5.6,i<votes.length?colors[votes[i]]:"#dfe7e5");
  totals.forEach((v,i)=>{
    const y=79+i*48;labelAt(229,y,data.labels[i]);labelAt(454,y,v,"end",15,true);
    bar(229,y+7,225,11,"#e6edeb");bar(229,y+7,225*v/data.votes.length,11,colors[i]);
  });
  labelAt(17,288,"Lớp nhiều phiếu nhất: "+data.labels[best(totals)],"start",16,true);
}
