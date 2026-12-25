"""Local educational demo. Run with Python 3.11 after installing requirements."""
import json
import math
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import joblib
import pandas as pd

assets = joblib.load(Path(__file__).with_name("loan_model"))
threshold = float(assets["threshold"])
yes_no = {"Yes": "نعم", "No": "لا"}
# Each numeric field has a minimum, maximum and step.
groups = {
    "الدخل والائتمان": {
        "Income": ("الدخل السنوي ($)", [1, 100000000, 1]),
        "CreditScore": ("الدرجة الائتمانية", [300, 850, 1]),
        "DTIRatio": ("الدين إلى الدخل (%)", [0, 100, 0.01]),
        "NumCreditLines": ("عدد خطوط الائتمان", [0, 100, 1]),
        "HasMortgage": ("رهن عقاري", yes_no),
        "HasCoSigner": ("كفيل", yes_no),
    },
    "تفاصيل القرض": {
        "LoanAmount": ("قيمة القرض ($)", [1, 100000000, 1]),
        "LoanTerm": ("مدة القرض بالأشهر", [1, 600, 1]),
        "InterestRate": ("الفائدة السنوية (%)", [0, 100, 0.01]),
        "LoanPurpose": ("الغرض من القرض", {"Home":"سكن","Auto":"سيارة","Business":"مشروع","Education":"تعليم","Other":"أخرى"}),
    },
    "البيانات الشخصية والعمل": {
        "Age": ("العمر بالسنوات", [18, 110, 1]),
        "MonthsEmployed": ("أشهر العمل", [0, 1104, 1]),
        "EmploymentType": ("نوع العمل", {"Full-time":"دوام كامل","Part-time":"دوام جزئي","Self-employed":"عمل حر","Unemployed":"بدون عمل"}),
        "Education": ("التعليم", {"High School":"ثانوية","Bachelor's":"بكالوريوس","Master's":"ماجستير","PhD":"دكتوراه"}),
        "MaritalStatus": ("الحالة الاجتماعية", {"Married":"متزوج","Single":"أعزب","Divorced":"مطلّق"}),
        "HasDependents": ("وجود مُعالين", yes_no),
    },
}
fields = {key: spec for group in groups.values() for key, spec in group.items()}
# DTIRatio is displayed as a percentage.
examples = [
    [120000,780,15,2,"Yes","No",15000,36,5.5,"Home",42,120,"Full-time","Master's","Married","Yes"],
    [25000,450,65,8,"No","No",50000,60,22,"Education",22,3,"Unemployed","High School","Single","No"],
    [250000,840,5,1,"No","Yes",10000,12,3.2,"Home",50,240,"Full-time","PhD","Married","No"],
]

def predict(data):
    row = {}
    for key, (_, spec) in fields.items():
        v = data[key]
        if isinstance(spec, dict):
            if v not in spec:
                raise ValueError
            row[key] = int(v == "Yes") if spec is yes_no else v
        else:
            v = float(v)
            if not math.isfinite(v) or not spec[0] <= v <= spec[1] or (spec[2] == 1 and not v.is_integer()):
                raise ValueError
            row[key] = v
    row["DTIRatio"] /= 100
    eps = 1e-6
    row["Income_per_Loan"] = row["Income"] / (row["LoanAmount"] + eps)
    row["DTI_x_Rate"] = row["DTIRatio"] * row["InterestRate"]
    row["Monthly_Repayment"] = row["LoanAmount"] / (row["LoanTerm"] + eps)
    row["Debt_Service_Ratio"] = row["Monthly_Repayment"] / (row["Income"] / 12 + eps)
    x = pd.DataFrame([row])[assets["features"]]
    return float(assets["full_pipeline"].predict_proba(x)[0, 1])

PAGE = """<!doctype html><html lang="ar" dir="rtl"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>تقدير احتمال التعثّر</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f2f5f7;color:#132f42;font:15px Tahoma,Arial,sans-serif}
main{max-width:1100px;margin:auto;padding:28px 20px}header,.row{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap}
h1{font-size:27px;margin:0}small,p{color:#526879;line-height:1.8}header span{color:#086e67;background:#def2ed;border-radius:25px;padding:7px 15px}
form{display:grid;grid-template-columns:1fr 310px;gap:18px;align-items:start;margin-top:20px}
section,aside{background:white;border:1px solid #dce5ea;border-radius:17px;padding:21px}
article{display:grid;grid-template-columns:repeat(3,1fr);gap:13px}
h2{font-size:16px;grid-column:1/-1;margin:8px 0 0;color:#17665f}
article+article{border-top:1px solid #e6edef;margin-top:19px;padding-top:11px}
label{font-size:14px}input,select,button{font:inherit;border:1px solid #cbd9df;border-radius:8px;background:#fbfcfd;padding:9px;color:inherit;width:100%;margin-top:7px}
input{direction:ltr;text-align:right}button{background:#08776c;color:white;font-weight:bold;cursor:pointer;border:0;padding:14px}
button:hover{background:#055950}aside{position:sticky;top:15px}aside select{margin-bottom:20px}
#result{background:#112f42;border-radius:13px;padding:18px;color:white;margin-bottom:13px}
strong{display:block;font: bold 42px Arial;margin:18px 0;text-align:right}
.track{position:relative;height:8px;background:#375365;border-radius:5px;margin-bottom:14px}
#bar{height:100%;background:#56e1c1;border-radius:5px;width:0}i{position:absolute;top:-4px;height:16px;width:2px;background:white}
#decision{font-weight:bold;margin:16px 0 4px}aside p{font-size:13px;margin-bottom:0}
@media(max-width:800px){form{grid-template-columns:1fr}article{grid-template-columns:repeat(2,minmax(0,1fr))}main{padding:16px 10px}section{padding:14px}h1{font-size:22px}}
</style>
<main><header><h1>تقدير احتمال التعثّر في سداد القرض</h1><span>تجربة تعليمية · LightGBM</span></header>
<p>عدّل البيانات أو اختر مثالاً جاهزاً، ثم اضغط على زر الحساب. أدخل النسب بالمئة، مثلاً 15 تعني 15%.</p>
<form id="form"><section id="inputs"></section><aside>
<label>تعبئة بيانات تجريبية<select id="preset"><option>المثال الأول</option><option>المثال الثاني</option><option>المثال الثالث</option><option disabled>بيانات معدّلة</option></select></label>
<div id="result" aria-live="polite">احتمال التعثّر
<strong id="score" dir="ltr">—</strong><div class="track"><div id="bar"></div><i></i></div>
<div class="row">عتبة القرار<b id="limit" dir="ltr"></b></div><div id="decision"></div></div>
<button>احسب احتمال التعثّر</button>
<p>تعمل التجربة محلياً. بعض الأمثلة تتجاوز نطاق بيانات التدريب. النتائج للشرح فقط، ولا تصلح لاتخاذ قرارات إقراض فعلية.</p>
</aside></form></main>
<script>
const [groups,samples,t] = CONFIG;
const get=id=>document.getElementById(id), form=get('form'), preset=get('preset');
const pct=v=>(100*v).toFixed(2)+'%';
get('limit').textContent=pct(t);document.querySelector('i').style.right=pct(t);
for(const [title,group] of Object.entries(groups)){
 const a=document.createElement('article');get('inputs').append(a);
 const h=document.createElement('h2');h.textContent=title;a.append(h);
 for(const [key,[label,spec]] of Object.entries(group)){
  const l=document.createElement('label');l.textContent=label;a.append(l);
  const num=Array.isArray(spec), el=document.createElement(num?'input':'select');
  el.name=key;el.required=true;l.append(el);
  if(num){el.type='number';[el.min,el.max,el.step]=spec}
  else for(const [val,txt] of Object.entries(spec))el.add(new Option(txt,val));
 }
}
let revision=0;
function reset(){revision++;get('score').textContent='—';get('bar').style.width='0';get('decision').textContent='بانتظار الحساب'}
function fill(){reset();form.querySelectorAll('section [name]').forEach((e,i)=>e.value=samples[preset.selectedIndex][i])}
preset.onchange=fill;get('inputs').oninput=()=>{preset.selectedIndex=3;reset()};preset.selectedIndex=0;fill();
form.onsubmit=async e=>{
 e.preventDefault();reset();const id=revision;get('decision').textContent='جارٍ الحساب…';
 try{
 const res=await fetch('/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(Object.fromEntries(new FormData(form)))});
 if(!res.ok)throw Error();const p=await res.json();if(revision!==id)return;
 get('score').textContent=pct(p);get('bar').style.width=pct(p);
 get('bar').style.background=p>=t?'#ffad77':'#56e1c1';
 get('decision').textContent=p>=t?'رفض تجريبي · Reject':'قبول تجريبي · Approve';
 }catch{if(revision===id)get('decision').textContent='تعذّر الحساب. تأكد من البيانات وتشغيل البرنامج.'}
};
</script></html>""".replace("CONFIG", json.dumps([groups,examples,threshold]))

class Handler(BaseHTTPRequestHandler):
    def respond(self, body, mime, status=200):
        raw = body.encode()
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path == "/":
            self.respond(PAGE, "text/html")
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path != "/predict" or self.headers.get("Content-Type") != "application/json":
            return self.send_error(400)
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= 8192:
                raise ValueError
            p = predict(json.loads(self.rfile.read(size)))
        except (KeyError, ValueError, TypeError, OverflowError):
            return self.send_error(400)
        self.respond(json.dumps(p), "application/json")

if __name__ == "__main__":
    try:
        server = HTTPServer(("127.0.0.1", 8766), Handler)
    except OSError:
        server = HTTPServer(("127.0.0.1", 0), Handler)
    with server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print("Open", url, " | Stop: Ctrl+C", flush=True)
        webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
