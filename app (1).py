from flask import Flask, request, jsonify
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.metrics import silhouette_score, accuracy_score
from sklearn.model_selection import cross_val_score, train_test_split
import warnings
warnings.filterwarnings('ignore')
import os

HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1.0"/>
<title>Car Price Intelligence System</title>
<style>
 :root{
 --bg:#0f1117;--surface:#1a1d2e;--surface2:#242740;--accent:#6c63ff;
 --accent2:#00d4aa;--accent3:#ff6584;--text:#e8eaf6;--muted:#8892b0;
 --border:#2d3153;--success:#00d4aa;--warning:#ffd166;--danger:#ff6584;
 --radius:12px;--shadow:0 8px 32px rgba(0,0,0,0.4);
 }
 *{box-sizing:border-box;margin:0;padding:0}
 body{background:var(--bg);color:var(--text);font-family:'Segoe UI',system-ui,sans-serif;min-height:100vh}
 /* NAV */
 nav{background:linear-gradient(135deg,#1a1d2e,#242740);border-bottom:1px solid var(--border);
 padding:0 2rem;display:flex;align-items:center;gap:1rem;position:sticky;top:0;z-index:100;
 box-shadow:var(--shadow)}
 nav h1{font-size:1.3rem;font-weight:700;background:linear-gradient(135deg,var(--accent),var(--accent2));
 -webkit-background-clip:text;-webkit-text-fill-color:transparent;padding:1rem 0}
 nav .tagline{color:var(--muted);font-size:.8rem}
 .nav-tabs{display:flex;gap:0;margin-left:auto}
 .nav-tab{padding:.8rem 1.4rem;cursor:pointer;border:none;background:transparent;color:var(--muted);
 font-size:.9rem;font-weight:500;border-bottom:3px solid transparent;transition:all .3s;white-space:nowrap}
 .nav-tab:hover{color:var(--text);background:rgba(108,99,255,.1)}
 .nav-tab.active{color:var(--accent);border-bottom-color:var(--accent);background:rgba(108,99,255,.08)}
 /* MAIN */
 main{max-width:1200px;margin:0 auto;padding:2rem 1.5rem}
 .tab-panel{display:none}.tab-panel.active{display:block}
 /* CARDS */
 .card{background:var(--surface);border:1px solid var(--border);border-radius:var(--radius);
 padding:1.5rem;margin-bottom:1.5rem;box-shadow:var(--shadow)}
 .card-title{font-size:1rem;font-weight:600;color:var(--accent);margin-bottom:1rem;
 display:flex;align-items:center;gap:.5rem}
 .card-title span{font-size:1.2rem}
 /* GRID */
 .grid{display:grid;gap:1rem}
 .grid-2{grid-template-columns:repeat(auto-fill,minmax(220px,1fr))}
 .grid-3{grid-template-columns:repeat(auto-fill,minmax(180px,1fr))}
 /* FORM ELEMENTS */
 .form-group{display:flex;flex-direction:column;gap:.4rem}
 label{font-size:.8rem;font-weight:500;color:var(--muted);text-transform:uppercase;letter-spacing:.5px}
 input,select{background:var(--surface2);border:1px solid var(--border);border-radius:8px;
 color:var(--text);padding:.6rem .9rem;font-size:.9rem;width:100%;
 transition:border .2s,box-shadow .2s;outline:none}
 input:focus,select:focus{border-color:var(--accent);box-shadow:0 0 0 3px rgba(108,99,255,.15)}
 select option{background:var(--surface2)}
 /* PRICE RANGE */
 .price-range{display:flex;align-items:center;gap:.8rem}
 .price-range input{flex:1}
 .price-range span{color:var(--muted);font-size:.9rem;white-space:nowrap}
 /* BUTTONS */
 .btn{padding:.75rem 2rem;border:none;border-radius:8px;cursor:pointer;font-size:.9rem;
 font-weight:600;transition:all .25s;display:inline-flex;align-items:center;gap:.5rem}
 .btn-primary{background:linear-gradient(135deg,var(--accent),#4a42cc);color:#fff}
 .btn-primary:hover{filter:brightness(1.15);transform:translateY(-1px)}
 .btn-primary:disabled{opacity:.5;cursor:not-allowed;transform:none}
 .btn-secondary{background:var(--surface2);border:1px solid var(--border);color:var(--text)}
 .btn-secondary:hover{border-color:var(--accent);color:var(--accent)}
 /* RESULTS */
 .result-box{background:var(--surface2);border:1px solid var(--border);border-radius:var(--radius);
 padding:1.5rem;margin-top:1rem}
 .algo-badge{display:inline-flex;align-items:center;gap:.5rem;
 background:linear-gradient(135deg,rgba(108,99,255,.2),rgba(0,212,170,.2));
 border:1px solid var(--accent);border-radius:20px;padding:.4rem 1rem;
 font-size:.85rem;font-weight:600;color:var(--accent2);margin-bottom:1rem}
 .scores-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(200px,1fr));gap:.8rem;margin:1rem 0}
 .score-card{background:var(--surface);border:1px solid var(--border);border-radius:8px;padding:.8rem 1rem}
 .score-card .algo-name{font-size:.75rem;color:var(--muted);margin-bottom:.3rem}
 .score-card .score-val{font-size:1.1rem;font-weight:700}
 .score-card.best{border-color:var(--accent);background:rgba(108,99,255,.08)}
 .score-card.best .score-val{color:var(--accent2)}
 /* TABLE */
 .table-wrap{overflow-x:auto;margin-top:1rem;border-radius:8px;border:1px solid var(--border)}
 table{width:100%;border-collapse:collapse;font-size:.85rem}
 thead{background:var(--surface2)}
 th{padding:.8rem 1rem;text-align:left;color:var(--muted);font-weight:600;
 font-size:.75rem;text-transform:uppercase;letter-spacing:.5px;white-space:nowrap}
 td{padding:.7rem 1rem;border-top:1px solid var(--border);color:var(--text)}
 tr:hover td{background:rgba(108,99,255,.05)}
 .badge{padding:.2rem .7rem;border-radius:20px;font-size:.75rem;font-weight:600;display:inline-block}
 .badge-0{background:rgba(108,99,255,.2);color:#a09fff}
 .badge-1{background:rgba(0,212,170,.2);color:var(--accent2)}
 .badge-2{background:rgba(255,101,132,.2);color:var(--accent3)}
 /* HERO */
 .hero{text-align:center;padding:2rem 1rem;margin-bottom:2rem}
 .hero h2{font-size:2rem;font-weight:800;
 background:linear-gradient(135deg,var(--accent),var(--accent2),var(--accent3));
 -webkit-background-clip:text;-webkit-text-fill-color:transparent;margin-bottom:.5rem}
 .hero p{color:var(--muted);max-width:600px;margin:0 auto;line-height:1.6}
 /* STEP INDICATOR */
 .steps{display:flex;gap:1rem;margin-bottom:1.5rem;flex-wrap:wrap}
 .step{display:flex;align-items:center;gap:.5rem;padding:.5rem 1rem;
 background:var(--surface2);border:1px solid var(--border);border-radius:20px;
 font-size:.8rem;color:var(--muted)}
 .step.done{border-color:var(--accent2);color:var(--accent2)}
 .step-num{width:20px;height:20px;border-radius:50%;background:var(--border);
 display:flex;align-items:center;justify-content:center;font-size:.7rem;font-weight:700}
 .step.done .step-num{background:var(--accent2);color:#000}
 /* PREDICTED VALUE */
 .predict-result{text-align:center;padding:1.5rem;
 background:linear-gradient(135deg,rgba(108,99,255,.1),rgba(0,212,170,.1));
 border:1px solid var(--accent);border-radius:var(--radius);margin:1rem 0}
 .predict-result .pred-label{font-size:.85rem;color:var(--muted);margin-bottom:.5rem}
 .predict-result .pred-val{font-size:2.5rem;font-weight:800;color:var(--accent2)}
 /* TOP 5 */
 .top5{display:grid;gap:.5rem;margin-top:1rem}
 .top5-item{display:flex;align-items:center;gap:.8rem;padding:.6rem 1rem;
 background:var(--surface);border:1px solid var(--border);border-radius:8px}
 .top5-rank{font-size:.85rem;font-weight:700;color:var(--muted);width:20px}
 .top5-name{flex:1;font-weight:500}
 .top5-bar-wrap{width:120px;background:var(--border);border-radius:4px;height:6px;overflow:hidden}
 .top5-bar{height:100%;border-radius:4px;background:linear-gradient(90deg,var(--accent),var(--accent2))}
 .top5-pct{font-size:.8rem;color:var(--muted);width:50px;text-align:right}
 /* ALERT */
 .alert{padding:1rem;border-radius:8px;font-size:.9rem;margin-top:1rem}
 .alert-error{background:rgba(255,101,132,.1);border:1px solid var(--danger);color:var(--danger)}
 .alert-info{background:rgba(0,212,170,.1);border:1px solid var(--accent2);color:var(--accent2)}
 /* LOADER */
 .loader{display:none;text-align:center;padding:2rem;color:var(--muted)}
 .spinner{width:36px;height:36px;border:3px solid var(--border);border-top-color:var(--accent);
 border-radius:50%;animation:spin .8s linear infinite;margin:0 auto .8rem}
 @keyframes spin{to{transform:rotate(360deg)}}
 /* DIVIDER */
 .divider{height:1px;background:var(--border);margin:1.5rem 0}
 /* OVERVIEW */
 .stat-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(160px,1fr));gap:1rem}
 .stat-card{background:var(--surface2);border:1px solid var(--border);border-radius:var(--radius);
 padding:1.2rem;text-align:center}
 .stat-card .stat-val{font-size:1.8rem;font-weight:800;color:var(--accent);margin-bottom:.2rem}
 .stat-card .stat-label{font-size:.75rem;color:var(--muted);text-transform:uppercase;letter-spacing:.5px}
 /* responsive */
 @media(max-width:600px){
 nav{flex-wrap:wrap;padding:0 1rem}
 .nav-tabs{width:100%;overflow-x:auto}
 .nav-tab{padding:.6rem .9rem;font-size:.8rem}
 main{padding:1rem}
 }
</style>
</head>
<body>

<nav>
 <div>
 <h1>Car Price Prediction</h1>
 <div class="tagline">Get to know the true price of your car</div>
 </div>
 <div class="nav-tabs">
 <button class="nav-tab active" onclick="switchTab('overview')">Overview</button>
 <button class="nav-tab" onclick="switchTab('cluster')">Find cars that matches your preference</button>
 <button class="nav-tab" onclick="switchTab('classify')">get to know the best manufacturer for your preferences</button>
 <button class="nav-tab" onclick="switchTab('regression')">estimate cars price that you prefer</button>
 </div>
</nav>

<main>

<!-- OVERVIEW -->
<div id="tab-overview" class="tab-panel active">
 <div class="hero">
 <h2>Car Price Intelligence</h2>
 <p>Use machine learning to explore, group, classify and predict car attributes. Powered by real dataset with 1099 cars across 37 manufacturers.</p>
 </div>
 <div class="card">
 <div class="card-title">Dataset Summary</div>
 <div class="stat-grid">
 <div class="stat-card"><div class="stat-val">1,099</div><div class="stat-label">Total Cars</div></div>
 <div class="stat-card"><div class="stat-val">37</div><div class="stat-label">Manufacturers</div></div>
 <div class="stat-card"><div class="stat-val">16</div><div class="stat-label">Features</div></div>
 <div class="stat-card"><div class="stat-val">3</div><div class="stat-label">Price Tiers</div></div>
 </div>
 </div>
 <div class="grid grid-3">
 <div class="card" style="border-color:rgba(108,99,255,.4)">
 <div class="card-title">Clustering</div>
 <p style="color:var(--muted);font-size:.9rem;line-height:1.6">Filter cars by your preferences and price range. The system compares clustering algorithms and returns matching cars.</p>
 </div>
 <div class="card" style="border-color:rgba(0,212,170,.4)">
 <div class="card-title">Classification</div>
 <p style="color:var(--muted);font-size:.9rem;line-height:1.6">Find the best manufacturer for your needs. The system compares classification algorithms and recommends your ideal brand.</p>
 </div>
 <div class="card" style="border-color:rgba(255,101,132,.4)">
 <div class="card-title">Regression</div>
 <p style="color:var(--muted);font-size:.9rem;line-height:1.6">Predict car pricing from your preferred details using the regression model that fits best.</p>
 </div>
 </div>
 <div class="card">
 <div class="card-title">Price Categories</div>
 <div class="grid grid-3">
 <div class="score-card"><div class="algo-name"> Low Price</div><div class="score-val" style="color:var(--success)"><= $7,840</div></div>
 <div class="score-card"><div class="algo-name"> Medium Price</div><div class="score-val" style="color:var(--warning)">$7,840 - $21,169</div></div>
 <div class="score-card"><div class="algo-name"> High Price</div><div class="score-val" style="color:var(--danger)">>= $21,169</div></div>
 </div>
 </div>
</div>

<!-- CLUSTERING -->
<div id="tab-cluster" class="tab-panel">
 <div class="card">
 <div class="card-title">Car Clustering - Find Similar Cars</div>
 <p style="color:var(--muted);font-size:.85rem;margin-bottom:1.2rem">Set your preferences and price range. The best clustering algorithm (K-Means vs Agglomerative vs DBSCAN) will find cars that match.</p>

 <div class="card" style="background:var(--surface2)">
 <div class="card-title">Price Range (USD)</div>
 <div class="price-range">
 <span>$</span>
 <input type="number" id="c_price_min" placeholder="Min" min="0"/>
 <span>-</span>
 <input type="number" id="c_price_max" placeholder="Max" min="0"/>
 </div>
 </div>

 <div class="card" style="background:var(--surface2)">
 <div class="card-title">Car Attributes (optional filters)</div>
 <div class="grid grid-2">
 <div class="form-group">
 <label>Manufacturer</label>
 <select id="c_manufacturer"><option value="">Any</option></select>
 </div>
 <div class="form-group">
 <label>Category</label>
 <select id="c_category"><option value="">Any</option></select>
 </div>
 <div class="form-group">
 <label>Fuel Type</label>
 <select id="c_fuel_type"><option value="">Any</option></select>
 </div>
 <div class="form-group">
 <label>Gear Box</label>
 <select id="c_gear_box_type"><option value="">Any</option></select>
 </div>
 <div class="form-group">
 <label>Drive Wheels</label>
 <select id="c_drive_wheels"><option value="">Any</option></select>
 </div>
 <div class="form-group">
 <label>Leather Interior</label>
 <select id="c_leather_interior"><option value="">Any</option><option>Yes</option><option>No</option></select>
 </div>
 <div class="form-group">
 <label>Wheel</label>
 <select id="c_wheel"><option value="">Any</option></select>
 </div>
 <div class="form-group">
 <label>Color</label>
 <select id="c_color"><option value="">Any</option></select>
 </div>
 <div class="form-group">
 <label>Prod. Year (min)</label>
 <input type="number" id="c_prod_year" placeholder="e.g. 2010"/>
 </div>
 <div class="form-group">
 <label>Cylinders</label>
 <select id="c_cylinders"><option value="">Any</option></select>
 </div>
 <div class="form-group">
 <label>Airbags (min)</label>
 <input type="number" id="c_airbags" placeholder="e.g. 4" min="0"/>
 </div>
 <div class="form-group">
 <label>Doors</label>
 <select id="c_doors"><option value="">Any</option></select>
 </div>
 </div>
 </div>

 <button class="btn btn-primary" onclick="runClustering()" id="btn_cluster">
 Find Matching Cars
 </button>
 </div>

 <div class="loader" id="loader_cluster"><div class="spinner"></div>Running K-Means, Agglomerative & DBSCAN...</div>
 <div id="cluster_result"></div>
</div>

<!-- CLASSIFICATION -->
<div id="tab-classify" class="tab-panel">
 <div class="card">
 <div class="card-title">Manufacturer Classification - Find Your Best Match</div>
 <p style="color:var(--muted);font-size:.85rem;margin-bottom:1.2rem">Enter your preferences below. ID3 Decision Tree and Naive Bayes will compete - the more accurate one predicts your ideal manufacturer.</p>

 <div class="card" style="background:var(--surface2)">
 <div class="card-title">Your Preferences</div>
 <div class="grid grid-2">
 <div class="form-group">
 <label>Category</label>
 <select id="cl_category"></select>
 </div>
 <div class="form-group">
 <label>Fuel Type</label>
 <select id="cl_fuel_type"></select>
 </div>
 <div class="form-group">
 <label>Gear Box</label>
 <select id="cl_gear_box_type"></select>
 </div>
 <div class="form-group">
 <label>Drive Wheels</label>
 <select id="cl_drive_wheels"></select>
 </div>
 <div class="form-group">
 <label>Leather Interior</label>
 <select id="cl_leather_interior"><option>Yes</option><option>No</option></select>
 </div>
 <div class="form-group">
 <label>Wheel Side</label>
 <select id="cl_wheel"></select>
 </div>
 <div class="form-group">
 <label>Color</label>
 <select id="cl_color"></select>
 </div>
 <div class="form-group">
 <label>Doors</label>
 <select id="cl_doors"></select>
 </div>
 <div class="form-group">
 <label>Production Year</label>
 <input type="number" id="cl_prod_year" placeholder="e.g. 2015" value="2015"/>
 </div>
 <div class="form-group">
 <label>Engine Volume (L)</label>
 <input type="number" id="cl_engine_volume" placeholder="e.g. 2.0" value="2.0" step="0.1"/>
 </div>
 <div class="form-group">
 <label>Cylinders</label>
 <select id="cl_cylinders"></select>
 </div>
 <div class="form-group">
 <label>Airbags</label>
 <input type="number" id="cl_airbags" placeholder="e.g. 6" value="6" min="0" max="16"/>
 </div>
 <div class="form-group">
 <label>Mileage (km)</label>
 <input type="number" id="cl_mileage" placeholder="e.g. 80000" value="80000"/>
 </div>
 <div class="form-group">
 <label>Levy ($)</label>
 <input type="number" id="cl_levy" placeholder="e.g. 1000" value="1000"/>
 </div>
 </div>
 </div>

 <button class="btn btn-primary" onclick="runClassification()" id="btn_classify">
 Find Best Manufacturer
 </button>
 </div>

 <div class="loader" id="loader_classify"><div class="spinner"></div>Training ID3 & Naive Bayes classifiers...</div>
 <div id="classify_result"></div>
</div>

<!-- REGRESSION -->
<div id="tab-regression" class="tab-panel">
 <div class="card">
 <div class="card-title">Attribute Regression - Predict Any Value</div>
 <p style="color:var(--muted);font-size:.85rem;margin-bottom:1.2rem">Choose what to predict and fill in your car details. The regression model estimates the value from your preferred car details.</p>

 <div class="card" style="background:var(--surface2)">
 <div class="card-title">Choose Target to Predict</div>
 <div class="form-group" style="max-width:280px">
 <label>Predict Attribute</label>
 <select id="reg_target" onchange="updateRegressionLabel()">
 <option value="Price">Price ($)</option>
 <option value="Levy">Levy ($)</option>
 <option value="Mileage">Mileage (km)</option>
 <option value="Engine volume">Engine Volume (L)</option>
 <option value="Cylinders">Cylinders</option>
 <option value="Airbags">Airbags</option>
 </select>
 </div>
 </div>

 <div class="card" style="background:var(--surface2)">
 <div class="card-title">Car Details (Input Features)</div>
 <div class="grid grid-2">
 <div class="form-group">
 <label>Manufacturer</label>
 <select id="r_manufacturer"></select>
 </div>
 <div class="form-group">
 <label>Model</label>
 <select id="r_model"></select>
 </div>
 <div class="form-group">
 <label>Category</label>
 <select id="r_category"></select>
 </div>
 <div class="form-group">
 <label>Fuel Type</label>
 <select id="r_fuel_type"></select>
 </div>
 <div class="form-group">
 <label>Gear Box</label>
 <select id="r_gear_box_type"></select>
 </div>
 <div class="form-group">
 <label>Drive Wheels</label>
 <select id="r_drive_wheels"></select>
 </div>
 <div class="form-group">
 <label>Leather Interior</label>
 <select id="r_leather_interior"><option>Yes</option><option>No</option></select>
 </div>
 <div class="form-group">
 <label>Wheel Side</label>
 <select id="r_wheel"></select>
 </div>
 <div class="form-group">
 <label>Color</label>
 <select id="r_color"></select>
 </div>
 <div class="form-group">
 <label>Doors</label>
 <select id="r_doors"></select>
 </div>
 <div class="form-group">
 <label>Production Year</label>
 <input type="number" id="r_prod_year" placeholder="e.g. 2015" value="2015"/>
 </div>
 <div class="form-group">
 <label>Engine Volume (L)</label>
 <input type="number" id="r_engine_volume" placeholder="e.g. 2.0" value="2.0" step="0.1"/>
 </div>
 <div class="form-group">
 <label>Cylinders</label>
 <select id="r_cylinders"></select>
 </div>
 <div class="form-group">
 <label>Airbags</label>
 <input type="number" id="r_airbags" placeholder="e.g. 6" value="6"/>
 </div>
 <div class="form-group">
 <label>Mileage (km)</label>
 <input type="number" id="r_mileage" placeholder="e.g. 80000" value="80000"/>
 </div>
 <div class="form-group">
 <label>Levy ($)</label>
 <input type="number" id="r_levy" placeholder="e.g. 1000" value="1000"/>
 </div>
 </div>
 </div>

 <button class="btn btn-primary" onclick="runRegression()" id="btn_reg">
 Predict Value
 </button>
 </div>

 <div class="loader" id="loader_reg"><div class="spinner"></div>Training all 4 regression models...</div>
 <div id="reg_result"></div>
</div>

</main>

<script>
let OPTIONS = {};

async function loadOptions(){
 const res = await fetch('/api/options');
 OPTIONS = await res.json();

 // Cluster selects
 fillSelect('c_manufacturer', OPTIONS.manufacturers);
 fillSelect('c_category', OPTIONS.categories);
 fillSelect('c_fuel_type', OPTIONS.fuel_types);
 fillSelect('c_gear_box_type', OPTIONS.gear_types);
 fillSelect('c_drive_wheels', OPTIONS.drive_wheels);
 fillSelect('c_wheel', OPTIONS.wheels);
 fillSelect('c_color', OPTIONS.colors);
 fillSelect('c_cylinders', OPTIONS.cylinders);
 fillSelect('c_doors', OPTIONS.doors);
 document.getElementById('c_price_min').value = OPTIONS.price_min;
 document.getElementById('c_price_max').value = OPTIONS.price_max;

 // Classify selects
 fillSelectReq('cl_category', OPTIONS.categories);
 fillSelectReq('cl_fuel_type', OPTIONS.fuel_types);
 fillSelectReq('cl_gear_box_type', OPTIONS.gear_types);
 fillSelectReq('cl_drive_wheels', OPTIONS.drive_wheels);
 fillSelectReq('cl_wheel', OPTIONS.wheels);
 fillSelectReq('cl_color', OPTIONS.colors);
 fillSelectReq('cl_cylinders', OPTIONS.cylinders);
 fillSelectReq('cl_doors', OPTIONS.doors);

 // Regression selects
 fillSelectReq('r_manufacturer', OPTIONS.manufacturers);
 fillSelectReq('r_model', OPTIONS.models);
 fillSelectReq('r_category', OPTIONS.categories);
 fillSelectReq('r_fuel_type', OPTIONS.fuel_types);
 fillSelectReq('r_gear_box_type', OPTIONS.gear_types);
 fillSelectReq('r_drive_wheels', OPTIONS.drive_wheels);
 fillSelectReq('r_wheel', OPTIONS.wheels);
 fillSelectReq('r_color', OPTIONS.colors);
 fillSelectReq('r_cylinders', OPTIONS.cylinders);
 fillSelectReq('r_doors', OPTIONS.doors);
}

function fillSelect(id, arr){
 const el = document.getElementById(id);
 if(!el) return;
 arr.forEach(v=>{ const o=document.createElement('option'); o.value=v; o.textContent=v; el.appendChild(o); });
}
function fillSelectReq(id, arr){
 const el = document.getElementById(id);
 if(!el) return;
 el.innerHTML='';
 arr.forEach(v=>{ const o=document.createElement('option'); o.value=v; o.textContent=v; el.appendChild(o); });
}

function switchTab(name){
 document.querySelectorAll('.tab-panel').forEach(p=>p.classList.remove('active'));
 document.querySelectorAll('.nav-tab').forEach(t=>t.classList.remove('active'));
 document.getElementById('tab-'+name).classList.add('active');
 event.target.classList.add('active');
}

function showLoader(id){ document.getElementById('loader_'+id).style.display='block'; }
function hideLoader(id){ document.getElementById('loader_'+id).style.display='none'; }

function priceCat(price){
 if(price <= 7840) return '<span class="badge badge-1">Low</span>';
 if(price <= 21169) return '<span class="badge badge-0">Medium</span>';
 return '<span class="badge badge-2">High</span>';
}

// CLUSTERING 
async function runClustering(){
 const btn = document.getElementById('btn_cluster');
 btn.disabled = true;
 showLoader('cluster');
 document.getElementById('cluster_result').innerHTML='';

 const filters = {};
 ['manufacturer','category','fuel_type','gear_box_type','drive_wheels',
 'leather_interior','wheel','color','cylinders','doors'].forEach(k=>{
 const el = document.getElementById('c_'+k);
 if(el && el.value) filters[k.replace('_',' ')] = el.value;
 });
 const pyear = document.getElementById('c_prod_year').value;
 if(pyear) filters['Prod. year'] = parseInt(pyear);
 const airbags = document.getElementById('c_airbags').value;
 if(airbags) filters['Airbags'] = parseInt(airbags);

 const body = {
 price_min: parseFloat(document.getElementById('c_price_min').value)||0,
 price_max: parseFloat(document.getElementById('c_price_max').value)||999999,
 filters
 };

 try{
 const res = await fetch('/api/cluster',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
 const data = await res.json();
 hideLoader('cluster');
 btn.disabled=false;

 if(data.error){
 document.getElementById('cluster_result').innerHTML=`<div class="alert alert-error">${data.error}</div>`;
 return;
 }

 const rows = data.cars.map(c=>`
 <tr>
 <td><strong>${c.Manufacturer}</strong></td>
 <td>${c.Model}</td>
 <td>${c['Prod. year']}</td>
 <td>$${c.Price.toLocaleString()}</td>
 <td>${priceCat(c.Price)}</td>
 <td>${c['Fuel type']}</td>
 <td>${c.Category}</td>
 <td>${c.Mileage?c.Mileage.toLocaleString()+' km':'-'}</td>
 <td><span class="badge badge-${c.Cluster%3}">${c.Cluster}</span></td>
 </tr>`).join('');

 document.getElementById('cluster_result').innerHTML=`
 <div class="result-box">
 <div class="algo-badge">Best Algorithm: ${data.algorithm}</div>
 <p style="color:var(--muted);font-size:.85rem;margin-bottom:1rem">
 Found <strong style="color:var(--text)">${data.total_found}</strong> cars matching your criteria. Showing top 50.
 </p>
 <h4 style="margin-bottom:.8rem;color:var(--muted);font-size:.85rem">MATCHING CARS</h4>
 <div class="table-wrap">
 <table>
 <thead><tr><th>Manufacturer</th><th>Model</th><th>Year</th><th>Price</th><th>Category</th><th>Fuel</th><th>Body</th><th>Mileage</th><th>Cluster</th></tr></thead>
 <tbody>${rows}</tbody>
 </table>
 </div>
 </div>`;
 }catch(e){
 hideLoader('cluster'); btn.disabled=false;
 document.getElementById('cluster_result').innerHTML=`<div class="alert alert-error">Server error: ${e.message}</div>`;
 }
}

// CLASSIFICATION 
async function runClassification(){
 const btn=document.getElementById('btn_classify');
 btn.disabled=true; showLoader('classify');
 document.getElementById('classify_result').innerHTML='';

 const input={
 'Category': document.getElementById('cl_category').value,
 'Fuel type': document.getElementById('cl_fuel_type').value,
 'Gear box type': document.getElementById('cl_gear_box_type').value,
 'Drive wheels': document.getElementById('cl_drive_wheels').value,
 'Leather interior': document.getElementById('cl_leather_interior').value,
 'Wheel': document.getElementById('cl_wheel').value,
 'Color': document.getElementById('cl_color').value,
 'Doors': document.getElementById('cl_doors').value,
 'Prod. year': parseInt(document.getElementById('cl_prod_year').value)||2015,
 'Engine volume': parseFloat(document.getElementById('cl_engine_volume').value)||2.0,
 'Cylinders': parseInt(document.getElementById('cl_cylinders').value)||4,
 'Airbags': parseInt(document.getElementById('cl_airbags').value)||6,
 'Mileage': parseInt(document.getElementById('cl_mileage').value)||80000,
 'Levy': parseInt(document.getElementById('cl_levy').value)||1000
 };

 try{
 const res = await fetch('/api/classify',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({input})});
 const data = await res.json();
 hideLoader('classify'); btn.disabled=false;

 if(data.error){
 document.getElementById('classify_result').innerHTML=`<div class="alert alert-error">${data.error}</div>`;
 return;
 }

 const top5Html = data.top5 ? data.top5.map((m,i)=>`
 <div class="top5-item">
 <div class="top5-rank">#${i+1}</div>
 <div class="top5-name">${m.manufacturer}</div>
 <div class="top5-bar-wrap"><div class="top5-bar" style="width:${Math.min(m.probability,100)}%"></div></div>
 <div class="top5-pct">${m.probability}%</div>
 </div>`).join('') : '';

 document.getElementById('classify_result').innerHTML=`
 <div class="result-box">
 <div class="algo-badge">Best Algorithm: ${data.algorithm}</div>
 <div class="predict-result">
 <div class="pred-label">Recommended Manufacturer</div>
 <div class="pred-val">${data.best_manufacturer}</div>
 </div>
 ${top5Html ? `<h4 style="margin:1rem 0 .6rem;color:var(--muted);font-size:.85rem">TOP 5 MANUFACTURERS FOR YOU</h4>
 <div class="top5">${top5Html}</div>` : ''}
 </div>`;
 }catch(e){
 hideLoader('classify'); btn.disabled=false;
 document.getElementById('classify_result').innerHTML=`<div class="alert alert-error">Server error: ${e.message}</div>`;
 }
}

// REGRESSION 
async function runRegression(){
 const btn=document.getElementById('btn_reg');
 btn.disabled=true; showLoader('reg');
 document.getElementById('reg_result').innerHTML='';

 const target = document.getElementById('reg_target').value;
 const input={
 'Manufacturer': document.getElementById('r_manufacturer').value,
 'Model': document.getElementById('r_model').value,
 'Category': document.getElementById('r_category').value,
 'Fuel type': document.getElementById('r_fuel_type').value,
 'Gear box type': document.getElementById('r_gear_box_type').value,
 'Drive wheels': document.getElementById('r_drive_wheels').value,
 'Leather interior': document.getElementById('r_leather_interior').value,
 'Wheel': document.getElementById('r_wheel').value,
 'Color': document.getElementById('r_color').value,
 'Doors': document.getElementById('r_doors').value,
 'Prod. year': parseInt(document.getElementById('r_prod_year').value)||2015,
 'Engine volume': parseFloat(document.getElementById('r_engine_volume').value)||2.0,
 'Cylinders': parseInt(document.getElementById('r_cylinders').value)||4,
 'Airbags': parseInt(document.getElementById('r_airbags').value)||6,
 'Mileage': parseInt(document.getElementById('r_mileage').value)||80000,
 'Levy': parseInt(document.getElementById('r_levy').value)||1000
 };

 try{
 const res = await fetch('/api/regression',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({target,input})});
 const data = await res.json();
 hideLoader('reg'); btn.disabled=false;

 if(data.error){
 document.getElementById('reg_result').innerHTML=`<div class="alert alert-error">${data.error}</div>`;
 return;
 }

 const predVal = typeof data.predicted_value === 'number'
 ? (target === 'Price'
 ? new Intl.NumberFormat('en-US',{style:'currency',currency:'USD',maximumFractionDigits:2}).format(data.predicted_value)
 : data.predicted_value.toLocaleString(undefined,{maximumFractionDigits:2}))
 : data.predicted_value;

 document.getElementById('reg_result').innerHTML=`
 <div class="result-box">
 <div class="algo-badge">Best Algorithm: ${data.algorithm}</div>
 <div class="predict-result">
 <div class="pred-label">Predicted ${data.target}</div>
 <div class="pred-val">${predVal}</div>
 </div>
 </div>`;
 }catch(e){
 hideLoader('reg'); btn.disabled=false;
 document.getElementById('reg_result').innerHTML=`<div class="alert alert-error">Server error: ${e.message}</div>`;
 }
}

function updateRegressionLabel(){ /* placeholder for dynamic label update */ }

loadOptions();
</script>
</body>
</html>
"""

app = Flask(__name__)

# Load & clean data
df_raw = pd.read_excel("C:\\Users\\abhas\\OneDrive\\Documents\\DA mini project\\car_price.xlsx")

def clean_data(df):
    df = df.copy()
    df['Mileage'] = df['Mileage'].astype(str).str.replace(' km','').str.replace(',','')
    df['Mileage'] = pd.to_numeric(df['Mileage'], errors='coerce')
    df['Engine volume'] = pd.to_numeric(df['Engine volume'], errors='coerce')
    df['Levy'] = pd.to_numeric(df['Levy'], errors='coerce')

    def fix_doors(v):
        if isinstance(v, str):
            return v
        try:
            if hasattr(v, 'month'):
                if v.month == 5:
                    return '4-May'
                if v.month == 3:
                    return '2-Mar'
        except Exception:
            pass
        return str(v)

    df['Doors'] = df['Doors'].apply(fix_doors)
    q33 = df['Price'].quantile(0.33)
    q66 = df['Price'].quantile(0.66)
    df['Price_Category'] = pd.cut(
        df['Price'],
        bins=[-np.inf, q33, q66, np.inf],
        labels=['Low', 'Medium', 'High']
    )
    df.dropna(subset=['Price'], inplace=True)
    return df

df = clean_data(df_raw)

FEATURES = [
    'Levy', 'Manufacturer', 'Model', 'Prod. year', 'Category',
    'Leather interior', 'Fuel type', 'Engine volume', 'Mileage',
    'Cylinders', 'Gear box type', 'Drive wheels', 'Doors', 'Wheel',
    'Color', 'Airbags'
]

CAT_COLS = [
    'Manufacturer', 'Model', 'Category', 'Leather interior', 'Fuel type',
    'Gear box type', 'Drive wheels', 'Doors', 'Wheel', 'Color'
]
NUM_COLS = ['Levy', 'Prod. year', 'Engine volume', 'Mileage', 'Cylinders', 'Airbags']

def encode_df(data):
    data = data.copy()
    for c in data.columns:
        if isinstance(data[c], pd.DataFrame):
            data[c] = data[c].iloc[:, 0]

    encoders = {}
    for c in CAT_COLS:
        if c in data.columns:
            le = LabelEncoder()
            col_vals = data[c].astype(str).values.ravel()
            data[c] = le.fit_transform(col_vals)
            encoders[c] = le
    return data, encoders

def get_unique(col):
    return sorted(df[col].dropna().unique().tolist(), key=str)

@app.route('/')
def index():
    return HTML_PAGE, 200, {'Content-Type': 'text/html; charset=utf-8'}

@app.route('/api/options')
def options():
    return jsonify({
        'manufacturers': get_unique('Manufacturer'),
        'models': get_unique('Model'),
        'categories': get_unique('Category'),
        'fuel_types': get_unique('Fuel type'),
        'gear_types': get_unique('Gear box type'),
        'drive_wheels': get_unique('Drive wheels'),
        'doors': get_unique('Doors'),
        'wheels': get_unique('Wheel'),
        'colors': get_unique('Color'),
        'cylinders': get_unique('Cylinders'),
        'price_min': int(df['Price'].min()),
        'price_max': int(df['Price'].max()),
        'year_min': int(df['Prod. year'].min()),
        'year_max': int(df['Prod. year'].max()),
        'attributes': ['Price', 'Levy', 'Prod. year', 'Engine volume', 'Mileage', 'Cylinders', 'Airbags']
    })

@app.route('/api/cluster', methods=['POST'])
def cluster():
    body = request.json
    price_min = float(body.get('price_min', 0))
    price_max = float(body.get('price_max', 999999))
    filters = body.get('filters', {})

    subset = df[(df['Price'] >= price_min) & (df['Price'] <= price_max)].copy()

    for k, v in filters.items():
        if v and v != '' and k in subset.columns:
            subset = subset[subset[k].astype(str) == str(v)]

    if len(subset) == 0:
        return jsonify({'error': 'No cars match your criteria. Please broaden your search.'}), 400

    feat_cols = [c for c in FEATURES if c in subset.columns]

    if len(subset) < 3:
        subset = subset.copy()
        subset['Cluster'] = 0
        cars = subset[['Manufacturer', 'Model', 'Prod. year', 'Price', 'Fuel type', 'Category', 'Mileage', 'Cluster']].head(50)
        return jsonify({
            'algorithm': 'Direct Match (too few cars to cluster)',
            'scores': {'K-Means': 'N/A', 'Agglomerative Clustering': 'N/A', 'DBSCAN': 'N/A'},
            'total_found': len(subset),
            'cars': cars.to_dict(orient='records')
        })

    X_enc, _ = encode_df(subset[feat_cols])
    X_enc.fillna(X_enc.mean(numeric_only=True), inplace=True)
    sc = StandardScaler()
    X_sc = sc.fit_transform(X_enc)

    n_clusters = min(3, len(subset) - 1) if len(subset) > 1 else 1
    results = {}

    try:
        km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        km_labels = km.fit_predict(X_sc)
        results['kmeans'] = silhouette_score(X_sc, km_labels) if len(set(km_labels)) > 1 else 0.0
    except Exception:
        results['kmeans'] = -1

    try:
        ag = AgglomerativeClustering(n_clusters=n_clusters)
        ag_labels = ag.fit_predict(X_sc)
        results['agglomerative'] = silhouette_score(X_sc, ag_labels) if len(set(ag_labels)) > 1 else 0.0
    except Exception:
        results['agglomerative'] = -1

    try:
        min_s = max(1, len(subset) // 10)
        db = DBSCAN(eps=2.0, min_samples=min_s)
        db_labels = db.fit_predict(X_sc)
        valid = db_labels != -1
        if valid.sum() > 1 and len(set(db_labels[valid])) > 1:
            results['dbscan'] = silhouette_score(X_sc[valid], db_labels[valid])
        else:
            results['dbscan'] = 0.0
    except Exception:
        results['dbscan'] = -1

    best_algo = max(results, key=results.get)

    if best_algo == 'kmeans':
        best_labels = KMeans(n_clusters=n_clusters, random_state=42, n_init=10).fit_predict(X_sc)
    elif best_algo == 'agglomerative':
        best_labels = AgglomerativeClustering(n_clusters=n_clusters).fit_predict(X_sc)
    else:
        min_s = max(1, len(subset) // 10)
        best_labels = DBSCAN(eps=2.0, min_samples=min_s).fit_predict(X_sc)

    subset = subset.copy()
    subset['Cluster'] = best_labels
    subset['Cluster'] = subset['Cluster'].replace(-1, 0)
    cars = subset[['Manufacturer', 'Model', 'Prod. year', 'Price', 'Fuel type', 'Category', 'Mileage', 'Cluster']].head(50)

    algo_names = {'kmeans': 'K-Means', 'agglomerative': 'Agglomerative Clustering', 'dbscan': 'DBSCAN'}
    return jsonify({
        'algorithm': algo_names[best_algo],
        'scores': {algo_names[k]: round(v, 4) if isinstance(v, float) else v for k, v in results.items()},
        'total_found': len(subset),
        'cars': cars.to_dict(orient='records')
    })

@app.route('/api/classify', methods=['POST'])
def classify():
    body = request.json
    user_input = body.get('input', {})

    cls_features = [f for f in FEATURES if f != 'Manufacturer']
    work = df[cls_features + ['Manufacturer']].dropna(subset=['Manufacturer']).copy()
    work.fillna(work.mode().iloc[0], inplace=True)

    X_enc, encoders = encode_df(work[cls_features])
    X_enc.fillna(0, inplace=True)
    le_man = LabelEncoder()
    y = le_man.fit_transform(work['Manufacturer'])

    X_train, X_test, y_train, y_test = train_test_split(X_enc, y, test_size=0.2, random_state=42)

    sc = StandardScaler()
    X_train_sc = sc.fit_transform(X_train)
    X_test_sc = sc.transform(X_test)

    id3 = DecisionTreeClassifier(criterion='entropy', random_state=42)
    id3.fit(X_train, y_train)
    id3_acc = accuracy_score(y_test, id3.predict(X_test))

    nb = GaussianNB()
    nb.fit(X_train_sc, y_train)
    nb_acc = accuracy_score(y_test, nb.predict(X_test_sc))

    best_algo = 'id3' if id3_acc >= nb_acc else 'naive_bayes'
    best_model = id3 if best_algo == 'id3' else nb

    user_row = {}
    for col in cls_features:
        key = col.lower().replace(' ', '_').replace('.', '')
        val = user_input.get(key, user_input.get(col))
        if val is None:
            val = work[col].mode().iloc[0]
        user_row[col] = val

    user_df = pd.DataFrame([user_row])
    for c in CAT_COLS:
        if c in user_df.columns and c in encoders:
            le = encoders[c]
            uval = str(user_df[c].iloc[0])
            user_df[c] = le.transform([uval]) if uval in le.classes_ else [0]
    for c in NUM_COLS:
        if c in user_df.columns:
            user_df[c] = pd.to_numeric(user_df[c], errors='coerce').fillna(0)

    user_arr = user_df[cls_features].values
    if best_algo == 'naive_bayes':
        user_arr = sc.transform(user_arr)

    pred_idx = best_model.predict(user_arr)[0]
    pred_man = le_man.inverse_transform([pred_idx])[0]

    proba = None
    if hasattr(best_model, 'predict_proba'):
        probs = best_model.predict_proba(user_arr)[0]
        top5_idx = probs.argsort()[-5:][::-1]
        proba = [{
            'manufacturer': le_man.inverse_transform([i])[0],
            'probability': round(float(probs[i]) * 100, 2)
        } for i in top5_idx]

    return jsonify({
        'algorithm': 'ID3 Decision Tree' if best_algo == 'id3' else 'Naive Bayes',
        'accuracies': {
            'ID3 Decision Tree': round(id3_acc * 100, 2),
            'Naive Bayes': round(nb_acc * 100, 2)
        },
        'best_manufacturer': pred_man,
        'top5': proba
    })

@app.route('/api/regression', methods=['POST'])
def regression():
    body = request.json
    target = body.get('target', 'Price')
    user_input = body.get('input', {})

    if target not in df.columns:
        return jsonify({'error': f'Target column {target} not found'}), 400

    predictors = [c for c in FEATURES if c in df.columns and c != target]
    work = df[predictors + [target]].dropna().copy()

    X_enc, encoders = encode_df(work[predictors])
    X_enc.fillna(X_enc.mean(numeric_only=True), inplace=True)
    y = pd.to_numeric(work[target], errors='coerce')
    valid = ~y.isna()
    X_enc = X_enc[valid]
    y = y[valid]

    if len(y) < 20:
        return jsonify({'error': 'Not enough data for regression.'}), 400

    sc = StandardScaler()
    X_sc = sc.fit_transform(X_enc)

    X_train, X_test, y_train, y_test = train_test_split(X_sc, y, test_size=0.2, random_state=42)

    scores = {}

    corrs = np.abs(np.corrcoef(X_sc.T, y)[:-1, -1])
    best_feat = np.argmax(corrs)
    lr1 = LinearRegression()
    lr1.fit(X_train[:, [best_feat]], y_train)
    scores['Linear Regression'] = max(0, lr1.score(X_test[:, [best_feat]], y_test))

    mlr = LinearRegression()
    mlr.fit(X_train, y_train)
    scores['Multiple Linear Regression'] = max(0, mlr.score(X_test, y_test))

    poly_pipe = Pipeline([('poly', PolynomialFeatures(degree=2)), ('lr', LinearRegression())])
    poly_pipe.fit(X_train[:, :5], y_train)
    scores['Polynomial Regression'] = max(0, poly_pipe.score(X_test[:, :5], y_test))

    y_bin = (y > y.median()).astype(int)
    _, y_test_bin = train_test_split(y_bin, test_size=0.2, random_state=42)
    logr = LogisticRegression(max_iter=500)
    logr.fit(X_train, y_bin.iloc[y_bin.index.isin(y_train.index)] if hasattr(y_bin, 'index') else y_bin[:len(y_train)])
    try:
        log_score = logr.score(X_test, y_test_bin)
    except Exception:
        log_score = 0.5
    scores['Logistic Regression'] = log_score

    best_algo = max(scores, key=scores.get)

    user_row = {}
    for col in predictors:
        key = col.lower().replace(' ', '_').replace('.', '')
        val = user_input.get(key, user_input.get(col))
        if val is None:
            try:
                val = pd.to_numeric(work[col], errors='raise').median()
            except Exception:
                val = work[col].mode().iloc[0]
        user_row[col] = val

    user_df = pd.DataFrame([user_row])
    for c in CAT_COLS:
        if c in user_df.columns and c in encoders:
            le = encoders[c]
            uval = str(user_df[c].iloc[0])
            user_df[c] = le.transform([uval]) if uval in le.classes_ else [0]
    for c in NUM_COLS:
        if c in user_df.columns:
            user_df[c] = pd.to_numeric(user_df[c], errors='coerce').fillna(0)

    user_arr = sc.transform(user_df[predictors].values)

    if best_algo == 'Linear Regression':
        pred = lr1.predict(user_arr[:, [best_feat]])[0]
    elif best_algo == 'Multiple Linear Regression':
        pred = mlr.predict(user_arr)[0]
    elif best_algo == 'Polynomial Regression':
        pred = poly_pipe.predict(user_arr[:, :5])[0]
    else:
        pred = logr.predict(user_arr)[0]
        pred = float(y.median()) if pred else float(y.median())

    return jsonify({
        'algorithm': best_algo,
        'r2_scores': {k: round(v * 100, 2) for k, v in scores.items()},
        'predicted_value': round(float(pred), 2) if isinstance(pred, (int, float, np.floating)) else pred,
        'target': target
    })

if __name__ == '__main__':
    app.run(debug=True, port=5000)

