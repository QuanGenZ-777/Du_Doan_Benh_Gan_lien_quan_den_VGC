function showTrainingPoints(data,model) {
  const svg=document.querySelector("#point-plot"), pick=document.querySelector("#point-id");
  const cls=document.querySelector("#ovr-class"), detail=document.querySelector("#point-detail");
  const palette=colors;
  document.querySelector("#ovr-control").hidden=model!=="logistic_regression";
  document.querySelector("#point-legend").replaceChildren(...data.labels.map((label,i)=>{
    const el=document.createElement("span");el.textContent="● "+(i+1)+" · "+label;el.style.color=palette[i];return el;
  }));
  const rows=[...data.points].sort((a,b)=>a.id-b.id);
  pick.replaceChildren(...rows.map(p=>new Option("ID "+p.id+" · "+data.labels[p.label],p.id)));
  if(model==="knn")pick.value=data.neighbors[0].id;
  function node(tag,attrs,value) {
    const el=document.createElementNS("http://www.w3.org/2000/svg",tag);
    Object.entries(attrs).forEach(([key,val])=>el.setAttribute(key,val));
    if(value!==undefined)el.textContent=value;
    svg.append(el);return el;
  }
  function draw(){
    svg.replaceChildren();
    const c=Number(cls.value), p=rows.find(r=>r.id===Number(pick.value));
    const knn=model==="knn", lr=model==="logistic_regression";
    const values=rows.map(r=>knn?r.alt:lr?r.scores[c]:r.split_value);
    let min=lr?0:Math.min(...values,knn?data.query.alt:Infinity), max=lr?1:Math.max(...values,knn?data.query.alt:-Infinity);
    const ast=rows.map(r=>r.ast);
    const low=knn?Math.min(...ast,data.query.ast):0, high=knn?Math.max(...ast,data.query.ast):3;
    const x=v=>100+550*(v-min)/(max-min||1), y=v=>255-218*(v-low)/(high-low||1);
    const coords=r=>[x(knn?r.alt:lr?r.scores[c]:r.split_value),y(knn?r.ast:r.label)];
    const line=(a,b,u,v,color)=>node("line",{x1:a,y1:b,x2:u,y2:v,stroke:color,"pointer-events":"none"});
    const txt=(a,b,v)=>node("text",{x:a,y:b,"text-anchor":"middle",fill:"#244745","font-size":13},v);
    line(95,28,95,263,"#859c98");line(95,263,660,263,"#859c98");
    for(let i=0;i<=4;i++){let v=min+(max-min)*i/4;txt(x(v),283,v.toFixed(2));}
    if(knn){for(let i=0;i<=3;i++){let v=low+(high-low)*i/3;txt(60,y(v)+4,v.toFixed(1));}}
    else data.labels.forEach((s,i)=>txt(47,y(i)+4,s));
    txt(73,17,knn?"AST tuần 1 (z)":"Nhãn thật");
    txt(375,308,knn?"ALT tuần 1 (z)":lr?"Điểm sigmoid · "+data.labels[c]:data.root.feature+" (z)");
    if(!knn&&!lr)line(x(data.root.threshold),22,x(data.root.threshold),262,"#b23f2b");
    rows.forEach(r=>{
      const [cx,cy]=coords(r), el=node("circle",{cx,cy,r:4.5,fill:palette[r.label],opacity:.68});
      const title=document.createElementNS(svg.namespaceURI,"title");
      title.textContent="Mẫu huấn luyện #"+r.id+" · "+data.labels[r.label];el.append(title);
      el.onclick=()=>{pick.value=r.id;draw();};
    });
    if(knn){
      const q=[x(data.query.alt),y(data.query.ast)];
      for(const n of data.neighbors.slice(0,data.k)){
        const r=rows.find(v=>v.id===n.id);line(...q,...coords(r),"#172f32");
      }
      const [a,b]=q;
      node("path",{d:"M "+a+" "+(b-7)+" l 7 7 -7 7 -7 -7 z",fill:"#141e1d","pointer-events":"none"});
    }
    const [a,b]=coords(p);
    node("circle",{cx:a,cy:b,r:8,fill:"none",stroke:"#202b29","stroke-width":2,"pointer-events":"none"});
    const label=txt(Math.max(104,Math.min(619,a)),Math.max(28,b-12),"#"+p.id+" · "+data.labels[p.label]);
    label.setAttribute("paint-order","stroke");label.setAttribute("stroke","white");label.setAttribute("stroke-width","3");label.setAttribute("pointer-events","none");
    const intro="Mẫu huấn luyện #"+p.id+" · nhãn gốc: "+data.labels[p.label]+". ";
    detail.textContent=intro+(knn?"ALT(z) = "+p.alt.toFixed(3)+", AST(z) = "+p.ast.toFixed(3)+".":lr?"Mẫu "+(p.label===c?"thuộc":"không thuộc")+" nhóm đang xét; điểm mô hình = "+p.scores[c].toFixed(4)+".":"Giá trị "+p.split_value.toFixed(3)+" so với ngưỡng "+data.root.threshold.toFixed(3)+" → nhánh "+(p.split_value<=data.root.threshold?"trái":"phải")+"; cây đầu tiên bỏ phiếu "+data.labels[p.tree_label]+".");
    document.querySelector("#point-title").textContent=knn?"Tìm các láng giềng gần nhất":lr?"Điểm của từng mẫu theo nhóm đang xét":"Một ngưỡng chia tập mẫu như thế nào?";
    document.querySelector("#point-caption").textContent=knn?"◆ Test ID "+data.sample+". Đường nối thể hiện "+data.k+" láng giềng theo "+data.dimension+" biến. Hai trục chỉ hiển thị ALT và AST. Các lượt bỏ phiếu: "+data.neighbors.slice(0,data.k).map(n=>"ID "+n.id+" ("+data.labels[n.label]+", d="+n.distance.toFixed(2)+")").join("; ")+".":lr?"Mỗi chấm là một mẫu train gốc. Điểm nằm càng xa về bên phải thì bộ phân loại OvR vừa học chấm lớp đang xét càng cao.":"Vạch đỏ là ngưỡng ở nút gốc của cây đầu tiên. Các chấm thể hiện toàn bộ train gốc khi đi qua nút này; cây được học từ bootstrap.";
  }
  pick.onchange=draw;cls.onchange=draw;draw();
}
