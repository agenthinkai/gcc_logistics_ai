"""
GCC LOGISTICS & SUPPLY CHAIN AI — 10 Model Mega Batch
AgenThink | Kuwait City
Models:
 1. Port Congestion Risk (classification)
 2. Last-Mile Delivery ETA (regression)
 3. Cold Chain Breach Risk (classification)
 4. Customs Clearance Duration (regression)
 5. Fleet Maintenance Prediction (classification)
 6. Warehouse Demand Forecasting (regression)
 7. Cross-Border Freight Cost (regression)
 8. Driver Fatigue Risk (classification)
 9. Supply Chain Disruption Risk (classification)
10. Halal Logistics Compliance (classification)
"""
import numpy as np, pandas as pd, matplotlib, warnings, json, os, joblib
matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.gridspec as gridspec
from sklearn.ensemble import (RandomForestRegressor, RandomForestClassifier,
    GradientBoostingRegressor, GradientBoostingClassifier,
    ExtraTreesRegressor, ExtraTreesClassifier)
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, r2_score, accuracy_score
warnings.filterwarnings('ignore'); np.random.seed(42)

OUT="/home/claude/gcc_logistics_ai"; os.makedirs(OUT,exist_ok=True)
DARK="#0A0E1A"; GOLD="#C9A84C"; TEAL="#2DD4BF"; GREEN="#34D399"
RED="#F87171"; BLUE="#60A5FA"; PURPLE="#A78BFA"; WHITE="#F9FAFB"
ORANGE="#FB923C"; CYAN="#67E8F9"

print("="*65+"\n  GCC LOGISTICS & SUPPLY CHAIN AI\n  AgenThink | Kuwait City\n"+"="*65)

def automl_reg(X_tr,y_tr,name):
    cands={"RandomForest":RandomForestRegressor(n_estimators=80,max_depth=10,random_state=42,n_jobs=-1),
           "GradientBoosting":GradientBoostingRegressor(n_estimators=80,max_depth=4,learning_rate=0.1,random_state=42),
           "ExtraTrees":ExtraTreesRegressor(n_estimators=80,max_depth=10,random_state=42,n_jobs=-1),
           "Ridge":Ridge(alpha=10.0),"DecisionTree":DecisionTreeRegressor(max_depth=8,random_state=42)}
    best_name,best_model,best_sc="RF",None,-np.inf; all_sc={}
    for n,m in cands.items():
        try:
            sc=float(cross_val_score(m,X_tr,y_tr,cv=3,scoring="r2",n_jobs=-1).mean())
            all_sc[n]=round(sc,4)
            if sc>best_sc: best_sc,best_name,best_model=sc,n,m
        except: pass
    if best_model is None: best_model=RandomForestRegressor(n_estimators=80,random_state=42,n_jobs=-1)
    best_model.fit(X_tr,y_tr); print(f"  [{name}] best={best_name} CV-R²={best_sc:.3f}")
    return best_model,best_name,float(best_sc),all_sc

def automl_clf(X_tr,y_tr,name):
    cands={"RandomForest":RandomForestClassifier(n_estimators=80,max_depth=10,random_state=42,n_jobs=-1),
           "GradientBoosting":GradientBoostingClassifier(n_estimators=80,max_depth=4,learning_rate=0.1,random_state=42),
           "ExtraTrees":ExtraTreesClassifier(n_estimators=80,max_depth=10,random_state=42,n_jobs=-1),
           "LogisticRegression":LogisticRegression(max_iter=300,random_state=42),
           "DecisionTree":DecisionTreeClassifier(max_depth=8,random_state=42)}
    best_name,best_model,best_sc="RF",None,-np.inf; all_sc={}
    for n,m in cands.items():
        try:
            sc=float(cross_val_score(m,X_tr,y_tr,cv=3,scoring="accuracy",n_jobs=-1).mean())
            all_sc[n]=round(sc,4)
            if sc>best_sc: best_sc,best_name,best_model=sc,n,m
        except: pass
    if best_model is None: best_model=RandomForestClassifier(n_estimators=80,random_state=42,n_jobs=-1)
    best_model.fit(X_tr,y_tr); print(f"  [{name}] best={best_name} CV-Acc={best_sc:.3f}")
    return best_model,best_name,float(best_sc),all_sc

def feat_imp(model,features):
    try: imp=model.feature_importances_
    except:
        try: imp=np.abs(model.coef_).flatten(); imp=imp/(imp.sum()+1e-9)
        except: return {}
    return dict(zip(features,np.round(imp.tolist(),4)))

results={}; models={}; N=12000

# 1. Port Congestion Risk
print("\n[1/10] Port Congestion Risk")
ports=["Shuwaikh","Shuaiba","Jebel Ali","King Abdulaziz","Hamad","Sohar","Salalah"]
le1=LabelEncoder().fit(ports)
df1=pd.DataFrame({"port":np.random.choice(ports,N,p=[0.20,0.15,0.25,0.15,0.10,0.08,0.07]),
    "month":np.random.randint(1,13,N),"day_of_week":np.random.randint(0,7,N),
    "vessels_in_port":np.random.poisson(25,N).clip(5,80),"vessels_waiting":np.random.poisson(8,N).clip(0,40),
    "crane_availability":np.random.beta(6,2,N),"berth_utilization":np.random.beta(6,2,N),
    "weather_score":np.random.choice([1,2,3,4,5],N),"sandstorm":np.random.binomial(1,0.06,N),
    "is_ramadan":np.random.binomial(1,0.08,N),"is_eid":np.random.binomial(1,0.04,N),
    "customs_staffing":np.random.beta(6,2,N),"import_volume_teu":np.random.lognormal(7,0.8,N).clip(500,50000),
    "export_volume_teu":np.random.lognormal(6.5,0.8,N).clip(200,30000),
    "reefer_pct":np.random.beta(2,6,N),"hazmat_pct":np.random.beta(1,10,N),
    "oil_price_usd":np.random.uniform(40,120,N),"shipping_index":np.random.lognormal(7,0.8,N).clip(500,15000),
    "truck_availability":np.random.beta(6,2,N),"it_system_status":np.random.beta(8,2,N)})
df1["port_enc"]=le1.transform(df1["port"])
cong_risk=(df1["berth_utilization"]*3+df1["vessels_waiting"]/5+df1["sandstorm"]*2
    +df1["is_ramadan"]*1.5+df1["is_eid"]*2+(df1["crane_availability"]<0.5).astype(int)*2
    +(df1["customs_staffing"]<0.5).astype(int)*2+(df1["it_system_status"]<0.5).astype(int)*1.5
    +(df1["weather_score"]>4).astype(int)*1+np.random.exponential(0.3,N))
df1["congested"]=(cong_risk>=cong_risk.quantile(0.72)).astype(int)
feats1=["port_enc","month","day_of_week","vessels_in_port","vessels_waiting","crane_availability",
        "berth_utilization","weather_score","sandstorm","is_ramadan","is_eid","customs_staffing",
        "import_volume_teu","export_volume_teu","reefer_pct","hazmat_pct","oil_price_usd",
        "shipping_index","truck_availability","it_system_status"]
X1,y1=df1[feats1].fillna(0),df1["congested"]
X1tr,X1te,y1tr,y1te=train_test_split(X1,y1,test_size=0.2,random_state=42)
m1,m1n,m1cv,m1a=automl_clf(X1tr,y1tr,"Port Congestion"); y1p=m1.predict(X1te)
results["port_congestion"]={"type":"classification","task":"Port Congestion Risk","best_algo":m1n,
    "cv_acc":m1cv,"test_acc":round(float(accuracy_score(y1te,y1p)),4),
    "all_scores":m1a,"features":feats1,"feature_importance":feat_imp(m1,feats1),
    "gcc_note":"Ramadan staffing cuts & sandstorms cause 30%+ throughput drops at GCC ports"}
models["port_congestion"]=m1

# 2. Last-Mile Delivery ETA
print("\n[2/10] Last-Mile Delivery ETA")
df2=pd.DataFrame({"distance_km":np.random.exponential(15,N).clip(0.5,80),
    "hour":np.random.randint(6,23,N),"day_of_week":np.random.randint(0,7,N),
    "is_ramadan":np.random.binomial(1,0.08,N),"is_eid":np.random.binomial(1,0.04,N),
    "temperature_c":np.random.choice([22,28,35,40,44,46],N),
    "sandstorm":np.random.binomial(1,0.05,N),"traffic_index":np.random.choice([1,2,3,4,5],N),
    "district":np.random.randint(1,7,N),"building_type":np.random.choice([1,2,3,4],N),
    "package_size":np.random.choice([1,2,3,4,5],N),"weight_kg":np.random.exponential(3,N).clip(0.1,50),
    "requires_signature":np.random.binomial(1,0.35,N),"cod":np.random.binomial(1,0.45,N),
    "customer_instructions":np.random.binomial(1,0.25,N),"driver_experience":np.random.exponential(3,N).clip(0,15),
    "vehicle_type":np.random.choice([1,2,3],N,p=[0.50,0.35,0.15]),
    "route_stops":np.random.poisson(8,N).clip(1,25),"gps_accuracy":np.random.beta(7,2,N),
    "address_quality":np.random.choice([1,2,3,4,5],N)})
df2["delivery_minutes"]=(df2["distance_km"]*3+df2["traffic_index"]*8+df2["route_stops"]*4
    +df2["sandstorm"]*20+df2["is_ramadan"]*(-10)+df2["temperature_c"]*0.3
    +(df2["address_quality"]<2).astype(int)*15+df2["cod"]*5+df2["requires_signature"]*5
    +df2["customer_instructions"]*8-df2["driver_experience"]*2+np.random.normal(20,8,N)).clip(5,240)
feats2=["distance_km","hour","day_of_week","is_ramadan","is_eid","temperature_c","sandstorm",
        "traffic_index","district","building_type","package_size","weight_kg","requires_signature",
        "cod","customer_instructions","driver_experience","vehicle_type","route_stops","gps_accuracy","address_quality"]
X2,y2=df2[feats2].fillna(0),df2["delivery_minutes"]
X2tr,X2te,y2tr,y2te=train_test_split(X2,y2,test_size=0.2,random_state=42)
m2,m2n,m2cv,m2a=automl_reg(X2tr,y2tr,"Delivery ETA"); y2p=m2.predict(X2te)
results["delivery_eta"]={"type":"regression","task":"Last-Mile Delivery ETA","best_algo":m2n,
    "cv_r2":m2cv,"test_r2":round(float(r2_score(y2te,y2p)),4),
    "test_mae":round(float(mean_absolute_error(y2te,y2p)),4),
    "all_scores":m2a,"features":feats2,"feature_importance":feat_imp(m2,feats2),
    "gcc_note":"COD (cash on delivery) 45% of GCC orders & address quality major ETA drivers"}
models["delivery_eta"]=m2

# 3. Cold Chain Breach Risk
print("\n[3/10] Cold Chain Breach Risk")
df3=pd.DataFrame({"product_type":np.random.choice([1,2,3,4,5,6],N),
    "target_temp_c":np.random.choice([-20,-10,2,4,8,15],N),
    "ambient_temp_c":np.random.choice([22,28,35,40,44,46],N),
    "journey_duration_hr":np.random.exponential(6,N).clip(0.5,72),
    "vehicle_age_yr":np.random.exponential(4,N).clip(0,20),
    "refrigeration_quality":np.random.choice([1,2,3,4,5],N),
    "loading_time_min":np.random.exponential(30,N).clip(5,180),
    "door_openings":np.random.poisson(5,N).clip(0,30),
    "is_ramadan":np.random.binomial(1,0.08,N),"sandstorm":np.random.binomial(1,0.05,N),
    "power_backup":np.random.binomial(1,0.70,N),"iot_monitoring":np.random.binomial(1,0.55,N),
    "driver_training":np.random.choice([1,2,3,4,5],N),"route_length_km":np.random.exponential(100,N).clip(10,800),
    "customs_hold_hr":np.random.exponential(4,N).clip(0,48),"halal_requirement":np.random.binomial(1,0.70,N),
    "humidity_target_pct":np.random.uniform(40,90,N),"last_maintenance_days":np.random.exponential(30,N).clip(0,180),
    "multiple_stops":np.random.binomial(1,0.45,N),"insurance_grade":np.random.choice([1,2,3,4,5],N)})
breach_risk=((df3["ambient_temp_c"]-df3["target_temp_c"].clip(0))*0.1
    +df3["door_openings"]*0.15+(df3["refrigeration_quality"]<2).astype(int)*3
    +df3["sandstorm"]*1.5+df3["customs_hold_hr"]*0.1+(df3["power_backup"]==0).astype(int)*2
    +(df3["last_maintenance_days"]>90).astype(int)*1.5+df3["journey_duration_hr"]*0.05
    +np.random.exponential(0.3,N))
df3["breach"]=(breach_risk>=breach_risk.quantile(0.72)).astype(int)
feats3=["product_type","target_temp_c","ambient_temp_c","journey_duration_hr","vehicle_age_yr",
        "refrigeration_quality","loading_time_min","door_openings","is_ramadan","sandstorm",
        "power_backup","iot_monitoring","driver_training","route_length_km","customs_hold_hr",
        "halal_requirement","humidity_target_pct","last_maintenance_days","multiple_stops","insurance_grade"]
X3,y3=df3[feats3].fillna(0),df3["breach"]
X3tr,X3te,y3tr,y3te=train_test_split(X3,y3,test_size=0.2,random_state=42)
m3,m3n,m3cv,m3a=automl_clf(X3tr,y3tr,"Cold Chain"); y3p=m3.predict(X3te)
results["cold_chain"]={"type":"classification","task":"Cold Chain Breach Risk","best_algo":m3n,
    "cv_acc":m3cv,"test_acc":round(float(accuracy_score(y3te,y3p)),4),
    "all_scores":m3a,"features":feats3,"feature_importance":feat_imp(m3,feats3),
    "gcc_note":"46°C ambient temps & Ramadan food import spikes make cold chain critical in GCC"}
models["cold_chain"]=m3

# 4. Customs Clearance Duration
print("\n[4/10] Customs Clearance Duration")
df4=pd.DataFrame({"shipment_type":np.random.choice([1,2,3,4,5,6],N),
    "origin_country_risk":np.random.choice([1,2,3,4,5],N,p=[0.30,0.30,0.20,0.15,0.05]),
    "value_kwd":np.random.lognormal(6,2,N).clip(10,500000),
    "num_line_items":np.random.poisson(8,N).clip(1,100),"weight_kg":np.random.lognormal(4,1.5,N).clip(0.1,5000),
    "hazmat":np.random.binomial(1,0.08,N),"food_item":np.random.binomial(1,0.25,N),
    "halal_cert_present":np.random.beta(7,2,N),"docs_complete":np.random.beta(8,2,N),
    "broker_quality":np.random.choice([1,2,3,4,5],N),"is_ramadan":np.random.binomial(1,0.08,N),
    "is_eid":np.random.binomial(1,0.04,N),"weekend":np.random.binomial(1,0.28,N),
    "customs_officer_workload":np.random.choice([1,2,3,4,5],N),
    "pre_clearance_submitted":np.random.binomial(1,0.55,N),"inspection_triggered":np.random.binomial(1,0.20,N),
    "govt_entity_importer":np.random.binomial(1,0.20,N),"e_customs":np.random.binomial(1,0.65,N),
    "prev_violations":np.random.poisson(0.3,N).clip(0,5),"perishable":np.random.binomial(1,0.20,N)})
df4["clearance_hours"]=(df4["num_line_items"]*0.3+df4["hazmat"]*12+df4["inspection_triggered"]*8
    +(df4["docs_complete"]<0.7).astype(int)*6+df4["is_ramadan"]*4+df4["is_eid"]*8
    +df4["weekend"]*5+(df4["halal_cert_present"]<0.5).astype(int)*df4["food_item"]*6
    +df4["prev_violations"]*3-df4["pre_clearance_submitted"]*3-df4["e_customs"]*2
    -df4["govt_entity_importer"]*3+np.random.exponential(4,N)).clip(1,120)
feats4=["shipment_type","origin_country_risk","value_kwd","num_line_items","weight_kg",
        "hazmat","food_item","halal_cert_present","docs_complete","broker_quality",
        "is_ramadan","is_eid","weekend","customs_officer_workload","pre_clearance_submitted",
        "inspection_triggered","govt_entity_importer","e_customs","prev_violations","perishable"]
X4,y4=df4[feats4].fillna(0),df4["clearance_hours"]
X4tr,X4te,y4tr,y4te=train_test_split(X4,y4,test_size=0.2,random_state=42)
m4,m4n,m4cv,m4a=automl_reg(X4tr,y4tr,"Customs Clearance"); y4p=m4.predict(X4te)
results["customs_clearance"]={"type":"regression","task":"Customs Clearance Duration","best_algo":m4n,
    "cv_r2":m4cv,"test_r2":round(float(r2_score(y4te,y4p)),4),
    "test_mae":round(float(mean_absolute_error(y4te,y4p)),4),
    "all_scores":m4a,"features":feats4,"feature_importance":feat_imp(m4,feats4),
    "gcc_note":"Halal cert & Ramadan staffing as unique GCC customs clearance time drivers"}
models["customs_clearance"]=m4

# 5. Fleet Maintenance Prediction
print("\n[5/10] Fleet Maintenance Prediction")
vehicle_types=["Truck-Heavy","Truck-Medium","Van","Reefer","Tanker","Bus","Crane","Forklift"]
le5=LabelEncoder().fit(vehicle_types)
df5=pd.DataFrame({"vehicle_type":np.random.choice(vehicle_types,N,p=[0.25,0.20,0.20,0.12,0.08,0.05,0.05,0.05]),
    "age_years":np.random.exponential(5,N).clip(0,20),"mileage_k":np.random.lognormal(5,1,N).clip(1,500),
    "engine_temp_c":np.random.normal(88,15,N).clip(60,130),"oil_pressure":np.random.normal(3.5,0.6,N).clip(1,6),
    "brake_wear_pct":np.random.beta(3,3,N),"tire_wear_pct":np.random.beta(3,3,N),
    "fuel_efficiency":np.random.normal(8,2,N).clip(2,20),"ambient_temp_c":np.random.choice([22,28,35,40,44,46],N),
    "days_since_service":np.random.exponential(60,N).clip(1,365),"fault_codes":np.random.poisson(1.5,N).clip(0,20),
    "driver_harshness":np.random.choice([1,2,3,4,5],N),"load_weight_pct":np.random.beta(6,2,N),
    "route_roughness":np.random.choice([1,2,3,4,5],N),"sandstorm_exposure":np.random.poisson(4,N).clip(0,20),
    "idle_hours_pct":np.random.beta(2,5,N),"ac_usage_pct":np.random.beta(7,2,N),
    "maintenance_quality":np.random.choice([1,2,3,4,5],N),"telematics":np.random.binomial(1,0.60,N),
    "prev_breakdowns_yr":np.random.poisson(0.8,N).clip(0,6)})
df5["vtype_enc"]=le5.transform(df5["vehicle_type"])
maint_risk=(df5["brake_wear_pct"]*3+df5["fault_codes"]*0.5+df5["prev_breakdowns_yr"]*1.5
    +(df5["days_since_service"]>180).astype(int)*2+(df5["engine_temp_c"]>105).astype(int)*2
    +df5["sandstorm_exposure"]*0.1+(df5["tire_wear_pct"]>0.8).astype(int)*1.5
    +df5["ambient_temp_c"]*0.03+df5["age_years"]*0.1+np.random.exponential(0.3,N))
df5["needs_maintenance"]=(maint_risk>=maint_risk.quantile(0.70)).astype(int)
feats5=["vtype_enc","age_years","mileage_k","engine_temp_c","oil_pressure","brake_wear_pct",
        "tire_wear_pct","fuel_efficiency","ambient_temp_c","days_since_service","fault_codes",
        "driver_harshness","load_weight_pct","route_roughness","sandstorm_exposure","idle_hours_pct",
        "ac_usage_pct","maintenance_quality","telematics","prev_breakdowns_yr"]
X5,y5=df5[feats5].fillna(0),df5["needs_maintenance"]
X5tr,X5te,y5tr,y5te=train_test_split(X5,y5,test_size=0.2,random_state=42)
m5,m5n,m5cv,m5a=automl_clf(X5tr,y5tr,"Fleet Maintenance"); y5p=m5.predict(X5te)
results["fleet_maintenance"]={"type":"classification","task":"Fleet Maintenance Prediction","best_algo":m5n,
    "cv_acc":m5cv,"test_acc":round(float(accuracy_score(y5te,y5p)),4),
    "all_scores":m5a,"features":feats5,"feature_importance":feat_imp(m5,feats5),
    "gcc_note":"Sandstorm dust & extreme heat AC load accelerate GCC fleet wear vs global norms"}
models["fleet_maintenance"]=m5

# 6. Warehouse Demand Forecasting
print("\n[6/10] Warehouse Demand Forecasting")
df6=pd.DataFrame({"warehouse_type":np.random.choice([1,2,3,4,5],N),
    "district":np.random.randint(1,7,N),"month":np.random.randint(1,13,N),
    "week_of_month":np.random.randint(1,5,N),"is_ramadan":np.random.binomial(1,0.08,N),
    "is_eid":np.random.binomial(1,0.04,N),"is_national_day":np.random.binomial(1,0.05,N),
    "ecommerce_season":np.random.binomial(1,0.15,N),"oil_price_usd":np.random.uniform(40,120,N),
    "gdp_growth":np.random.normal(3,2,N).clip(-2,8),"expat_population_k":np.random.lognormal(5,0.5,N).clip(100,2000),
    "import_volume_prev_mo":np.random.lognormal(7,0.8,N).clip(500,50000),
    "retail_sales_idx":np.random.normal(100,15,N).clip(60,150),
    "new_retailer_onboarding":np.random.poisson(3,N).clip(0,20),
    "warehouse_capacity_pct":np.random.beta(6,2,N),"automation_level":np.random.choice([1,2,3,4,5],N),
    "staff_availability":np.random.beta(6,2,N),"current_tenants":np.random.poisson(15,N).clip(1,50),
    "competitor_pricing":np.random.normal(100,15,N).clip(60,150),"year":np.random.randint(2018,2026,N)})
df6["occupancy_pct"]=(df6["warehouse_capacity_pct"]*0.5+df6["is_ramadan"]*0.08
    +df6["is_eid"]*0.05+df6["ecommerce_season"]*0.08+df6["gdp_growth"]*0.01
    +df6["oil_price_usd"]/400+np.random.normal(0.6,0.05,N)).clip(0.10,1.00)
feats6=["warehouse_type","district","month","week_of_month","is_ramadan","is_eid","is_national_day",
        "ecommerce_season","oil_price_usd","gdp_growth","expat_population_k","import_volume_prev_mo",
        "retail_sales_idx","new_retailer_onboarding","warehouse_capacity_pct","automation_level",
        "staff_availability","current_tenants","competitor_pricing","year"]
X6,y6=df6[feats6].fillna(0),df6["occupancy_pct"]
X6tr,X6te,y6tr,y6te=train_test_split(X6,y6,test_size=0.2,random_state=42)
m6,m6n,m6cv,m6a=automl_reg(X6tr,y6tr,"Warehouse Demand"); y6p=m6.predict(X6te)
results["warehouse_demand"]={"type":"regression","task":"Warehouse Demand Forecasting","best_algo":m6n,
    "cv_r2":m6cv,"test_r2":round(float(r2_score(y6te,y6p)),4),
    "test_mae":round(float(mean_absolute_error(y6te,y6p)),4),
    "all_scores":m6a,"features":feats6,"feature_importance":feat_imp(m6,feats6),
    "gcc_note":"Ramadan pre-stocking & ecommerce peaks drive GCC warehouse demand spikes"}
models["warehouse_demand"]=m6

# 7. Cross-Border Freight Cost
print("\n[7/10] Cross-Border Freight Cost")
routes=["Kuwait-UAE","Kuwait-Saudi","Kuwait-Jordan","Kuwait-Bahrain","Kuwait-Oman",
        "Kuwait-Qatar","Kuwait-Egypt","Kuwait-India","Kuwait-China","Kuwait-Europe"]
le7=LabelEncoder().fit(routes)
df7=pd.DataFrame({"route":np.random.choice(routes,N,p=[0.20,0.18,0.10,0.10,0.08,0.08,0.08,0.08,0.06,0.04]),
    "weight_kg":np.random.lognormal(4,1.5,N).clip(1,10000),"volume_cbm":np.random.lognormal(2,1.2,N).clip(0.01,200),
    "shipment_type":np.random.choice([1,2,3,4,5,6],N),"hazmat":np.random.binomial(1,0.06,N),
    "reefer":np.random.binomial(1,0.15,N),"urgent":np.random.binomial(1,0.20,N),
    "mode":np.random.choice([1,2,3,4],N,p=[0.45,0.30,0.15,0.10]),
    "fuel_price_idx":np.random.normal(100,20,N).clip(60,160),
    "oil_price_usd":np.random.uniform(40,120,N),"carrier_competition":np.random.choice([1,2,3,4,5],N),
    "is_ramadan":np.random.binomial(1,0.08,N),"is_eid":np.random.binomial(1,0.04,N),
    "border_wait_hr":np.random.exponential(4,N).clip(0.5,48),"insurance_required":np.random.binomial(1,0.65,N),
    "customs_complexity":np.random.choice([1,2,3,4,5],N),"distance_km":np.random.uniform(100,8000,N),
    "halal_cert_required":np.random.binomial(1,0.35,N),"consolidation":np.random.binomial(1,0.40,N),
    "booking_lead_days":np.random.exponential(5,N).clip(0,30)})
df7["route_enc"]=le7.transform(df7["route"])
df7["freight_cost_kwd"]=(df7["weight_kg"]*0.05+df7["distance_km"]*0.001+df7["hazmat"]*50
    +df7["reefer"]*30+df7["urgent"]*df7["weight_kg"]*0.03+df7["border_wait_hr"]*5
    +df7["fuel_price_idx"]/10+df7["is_ramadan"]*20+df7["is_eid"]*30
    +df7["volume_cbm"]*2+np.random.lognormal(3,0.5,N)).clip(5,50000)
feats7=["route_enc","weight_kg","volume_cbm","shipment_type","hazmat","reefer","urgent","mode",
        "fuel_price_idx","oil_price_usd","carrier_competition","is_ramadan","is_eid","border_wait_hr",
        "insurance_required","customs_complexity","distance_km","halal_cert_required","consolidation","booking_lead_days"]
X7,y7=df7[feats7].fillna(0),np.log1p(df7["freight_cost_kwd"])
X7tr,X7te,y7tr,y7te=train_test_split(X7,y7,test_size=0.2,random_state=42)
m7,m7n,m7cv,m7a=automl_reg(X7tr,y7tr,"Freight Cost"); y7p=m7.predict(X7te)
results["freight_cost"]={"type":"regression","task":"Cross-Border Freight Cost","best_algo":m7n,
    "cv_r2":m7cv,"test_r2":round(float(r2_score(y7te,y7p)),4),
    "test_mae":round(float(mean_absolute_error(y7te,y7p)),4),
    "all_scores":m7a,"features":feats7,"feature_importance":feat_imp(m7,feats7),
    "gcc_note":"GCC land border wait times & Eid demand surges as freight cost multipliers"}
models["freight_cost"]=m7

# 8. Driver Fatigue Risk
print("\n[8/10] Driver Fatigue Risk")
df8=pd.DataFrame({"hours_driven_today":np.random.exponential(6,N).clip(0,14),
    "hours_driven_week":np.random.exponential(40,N).clip(0,80),"shift_start_hour":np.random.randint(0,24,N),
    "sleep_hours_last":np.random.normal(6,1.5,N).clip(2,10),"temperature_c":np.random.choice([22,28,35,40,44,46],N),
    "is_night_shift":np.random.binomial(1,0.25,N),"is_ramadan":np.random.binomial(1,0.08,N),
    "driver_age":np.random.randint(20,60,N),"experience_years":np.random.exponential(5,N).clip(0,30),
    "route_monotony":np.random.choice([1,2,3,4,5],N),"vehicle_type":np.random.choice([1,2,3,4],N),
    "last_break_hr":np.random.exponential(1.5,N).clip(0,8),"heart_rate_avg":np.random.normal(75,15,N).clip(50,120),
    "eye_blink_rate":np.random.normal(15,5,N).clip(3,30),"caffeine_intake":np.random.poisson(2,N).clip(0,8),
    "medical_condition":np.random.binomial(1,0.08,N),"sandstorm":np.random.binomial(1,0.05,N),
    "lane_deviation_score":np.random.beta(2,5,N),"telematics_alert_hr":np.random.poisson(0.3,N).clip(0,5),
    "employer_compliance":np.random.beta(6,2,N)})
fatigue_risk=((df8["hours_driven_today"]>10).astype(int)*3+(df8["sleep_hours_last"]<5).astype(int)*2
    +df8["is_ramadan"]*2+(df8["is_night_shift"])*1.5+(df8["last_break_hr"]>3).astype(int)*1.5
    +(df8["temperature_c"]>42).astype(int)*1+df8["lane_deviation_score"]*3
    +df8["telematics_alert_hr"]*1+df8["sandstorm"]*1+np.random.exponential(0.3,N))
df8["fatigued"]=(fatigue_risk>=fatigue_risk.quantile(0.75)).astype(int)
feats8=["hours_driven_today","hours_driven_week","shift_start_hour","sleep_hours_last","temperature_c",
        "is_night_shift","is_ramadan","driver_age","experience_years","route_monotony","vehicle_type",
        "last_break_hr","heart_rate_avg","eye_blink_rate","caffeine_intake","medical_condition",
        "sandstorm","lane_deviation_score","telematics_alert_hr","employer_compliance"]
X8,y8=df8[feats8].fillna(0),df8["fatigued"]
X8tr,X8te,y8tr,y8te=train_test_split(X8,y8,test_size=0.2,random_state=42)
m8,m8n,m8cv,m8a=automl_clf(X8tr,y8tr,"Driver Fatigue"); y8p=m8.predict(X8te)
results["driver_fatigue"]={"type":"classification","task":"Driver Fatigue Risk Detection","best_algo":m8n,
    "cv_acc":m8cv,"test_acc":round(float(accuracy_score(y8te,y8p)),4),
    "all_scores":m8a,"features":feats8,"feature_importance":feat_imp(m8,feats8),
    "gcc_note":"Ramadan fasting drivers & 46°C heat significantly elevate GCC road fatigue risk"}
models["driver_fatigue"]=m8

# 9. Supply Chain Disruption Risk
print("\n[9/10] Supply Chain Disruption Risk")
df9=pd.DataFrame({"supplier_country_risk":np.random.choice([1,2,3,4,5],N,p=[0.30,0.25,0.20,0.15,0.10]),
    "supplier_concentration":np.random.beta(4,3,N),"single_source_pct":np.random.beta(3,5,N),
    "inventory_days":np.random.exponential(30,N).clip(1,120),"lead_time_days":np.random.exponential(15,N).clip(1,90),
    "demand_volatility":np.random.choice([1,2,3,4,5],N),"geopolitical_risk":np.random.uniform(1,10,N),
    "oil_price_usd":np.random.uniform(40,120,N),"shipping_disruption_idx":np.random.normal(100,30,N).clip(40,200),
    "port_congestion":np.random.choice([1,2,3,4,5],N),"customs_risk":np.random.choice([1,2,3,4,5],N),
    "forex_volatility":np.random.beta(2,6,N),"climate_risk":np.random.choice([1,2,3,4,5],N),
    "supplier_financial_health":np.random.choice([1,2,3,4,5],N),
    "num_backup_suppliers":np.random.poisson(2,N).clip(0,8),"digital_visibility":np.random.choice([1,2,3,4,5],N),
    "buffer_stock_days":np.random.exponential(10,N).clip(0,60),"local_content_pct":np.random.beta(1,8,N),
    "gcc_strategic_reserve":np.random.binomial(1,0.40,N),"pandemic_resilience":np.random.choice([1,2,3,4,5],N)})
sc_risk=(df9["supplier_concentration"]*2+df9["geopolitical_risk"]/5
    +(df9["inventory_days"]<7).astype(int)*2+(df9["num_backup_suppliers"]==0).astype(int)*2
    +df9["shipping_disruption_idx"]/100+df9["port_congestion"]*0.4
    +(df9["supplier_financial_health"]<2).astype(int)*2+np.random.exponential(0.3,N))
df9["disrupted"]=(sc_risk>=sc_risk.quantile(0.72)).astype(int)
feats9=["supplier_country_risk","supplier_concentration","single_source_pct","inventory_days",
        "lead_time_days","demand_volatility","geopolitical_risk","oil_price_usd","shipping_disruption_idx",
        "port_congestion","customs_risk","forex_volatility","climate_risk","supplier_financial_health",
        "num_backup_suppliers","digital_visibility","buffer_stock_days","local_content_pct",
        "gcc_strategic_reserve","pandemic_resilience"]
X9,y9=df9[feats9].fillna(0),df9["disrupted"]
X9tr,X9te,y9tr,y9te=train_test_split(X9,y9,test_size=0.2,random_state=42)
m9,m9n,m9cv,m9a=automl_clf(X9tr,y9tr,"Supply Chain Disruption"); y9p=m9.predict(X9te)
results["supply_chain"]={"type":"classification","task":"Supply Chain Disruption Risk","best_algo":m9n,
    "cv_acc":m9cv,"test_acc":round(float(accuracy_score(y9te,y9p)),4),
    "all_scores":m9a,"features":feats9,"feature_importance":feat_imp(m9,feats9),
    "gcc_note":"95% food import dependency & Strait of Hormuz risk as unique GCC supply chain factors"}
models["supply_chain"]=m9

# 10. Halal Logistics Compliance
print("\n[10/10] Halal Logistics Compliance")
df10=pd.DataFrame({"product_category":np.random.choice([1,2,3,4,5,6,7,8],N),
    "halal_cert_type":np.random.choice([1,2,3,4,5],N),"cert_issuing_body":np.random.choice([1,2,3,4,5,6],N),
    "origin_country":np.random.choice([1,2,3,4,5,6,7],N),"storage_segregated":np.random.beta(7,2,N),
    "transport_dedicated":np.random.beta(6,2,N),"no_cross_contamination":np.random.beta(7,2,N),
    "documentation_complete":np.random.beta(8,2,N),"last_audit_days":np.random.exponential(90,N).clip(0,365),
    "audit_score":np.random.beta(7,2,N),"staff_trained":np.random.beta(6,2,N),
    "temp_monitoring":np.random.binomial(1,0.65,N),"cleaning_protocol":np.random.beta(6,2,N),
    "alcohol_exposure_risk":np.random.beta(1,15,N),"pork_exposure_risk":np.random.beta(1,15,N),
    "supplier_halal_verified":np.random.beta(7,2,N),"traceability_system":np.random.binomial(1,0.55,N),
    "customer_complaints_yr":np.random.poisson(0.5,N).clip(0,10),
    "third_party_verified":np.random.binomial(1,0.45,N),"renewal_days_remaining":np.random.uniform(-30,365,N)})
halal_risk=((df10["storage_segregated"]<0.6).astype(int)*2+(df10["documentation_complete"]<0.7).astype(int)*2
    +(df10["no_cross_contamination"]<0.6).astype(int)*3+df10["alcohol_exposure_risk"]*5
    +df10["pork_exposure_risk"]*5+(df10["renewal_days_remaining"]<0).astype(int)*3
    +df10["customer_complaints_yr"]*0.5+(df10["audit_score"]<0.6).astype(int)*2
    +np.random.exponential(0.2,N))
df10["non_compliant"]=(halal_risk>=halal_risk.quantile(0.80)).astype(int)
feats10=["product_category","halal_cert_type","cert_issuing_body","origin_country","storage_segregated",
         "transport_dedicated","no_cross_contamination","documentation_complete","last_audit_days",
         "audit_score","staff_trained","temp_monitoring","cleaning_protocol","alcohol_exposure_risk",
         "pork_exposure_risk","supplier_halal_verified","traceability_system","customer_complaints_yr",
         "third_party_verified","renewal_days_remaining"]
X10,y10=df10[feats10].fillna(0),df10["non_compliant"]
X10tr,X10te,y10tr,y10te=train_test_split(X10,y10,test_size=0.2,random_state=42)
m10,m10n,m10cv,m10a=automl_clf(X10tr,y10tr,"Halal Compliance"); y10p=m10.predict(X10te)
results["halal_compliance"]={"type":"classification","task":"Halal Logistics Compliance","best_algo":m10n,
    "cv_acc":m10cv,"test_acc":round(float(accuracy_score(y10te,y10p)),4),
    "all_scores":m10a,"features":feats10,"feature_importance":feat_imp(m10,feats10),
    "gcc_note":"GCC $2.5T halal market — cross-contamination & cert renewal critical compliance gaps"}
models["halal_compliance"]=m10

# Dashboard
print("\nBuilding dashboard...")
plt.style.use("dark_background"); fig=plt.figure(figsize=(24,32),facecolor=DARK)
fig.suptitle("GCC Logistics & Supply Chain AI — 10 Model Mega Batch\nAgenThink | Kuwait City",
             fontsize=22,fontweight="bold",color=GOLD,y=0.99)
gs=gridspec.GridSpec(5,4,figure=fig,hspace=0.58,wspace=0.38,top=0.96,bottom=0.03,left=0.06,right=0.97)
score_vals=[r.get("test_r2",r.get("test_acc",0)) for r in results.values()]
score_types=["R²" if r["type"]=="regression" else "Acc" for r in results.values()]
pal=[RED,TEAL,ORANGE,BLUE,GREEN,GOLD,PURPLE,RED,CYAN,GREEN]
short=["Port\nCongestion","Delivery\nETA","Cold\nChain","Customs\nClearance",
       "Fleet\nMaintenance","Warehouse\nDemand","Freight\nCost",
       "Driver\nFatigue","Supply\nChain","Halal\nCompliance"]

ax0=fig.add_subplot(gs[0,:]); ax0.set_facecolor("#111827")
bars=ax0.bar(range(10),score_vals,color=pal,alpha=0.85,edgecolor=DARK,linewidth=1.5)
for bar,sv,st in zip(bars,score_vals,score_types):
    ax0.text(bar.get_x()+bar.get_width()/2,bar.get_height()+0.01,f"{st}:{sv:.3f}",
             ha="center",va="bottom",fontsize=8.5,color=WHITE,fontweight="bold")
ax0.set_xticks(range(10)); ax0.set_xticklabels(short,fontsize=9,color=WHITE)
ax0.set_ylim(0,1.18); ax0.axhline(0.8,color=GREEN,linestyle="--",alpha=0.5)
ax0.set_title("AutoML Performance — All 10 GCC Logistics & Supply Chain Models",color=GOLD,fontsize=13,pad=10)
ax0.tick_params(colors=WHITE); ax0.spines[["top","right"]].set_visible(False)

for row_idx,batch in enumerate([
    [("port_congestion",RED,"Port Features"),("delivery_eta",TEAL,"Delivery ETA vs Dist"),("cold_chain",ORANGE,"Cold Chain Features"),("customs_clearance",BLUE,"Customs Clearance Dist")],
    [("fleet_maintenance",GREEN,"Fleet Maintenance Feat"),("warehouse_demand",GOLD,"Warehouse Demand by Mo"),("freight_cost",PURPLE,"Freight by Route"),("driver_fatigue",RED,"Fatigue Features")]
],1):
    for col,(rkey,color,title) in enumerate(batch):
        ax=fig.add_subplot(gs[row_idx+1,col]); ax.set_facecolor("#111827")
        s=results[rkey].get("test_r2",results[rkey].get("test_acc",0))
        m="R²" if results[rkey]["type"]=="regression" else "Acc"
        if rkey=="delivery_eta":
            ax.scatter(df2["distance_km"].values[:2000],df2["delivery_minutes"].values[:2000],alpha=0.3,s=8,color=color)
            ax.set_xlabel("Distance (km)",color=WHITE,fontsize=8); ax.set_ylabel("Minutes",color=WHITE,fontsize=8)
        elif rkey=="customs_clearance":
            ax.hist(df4["clearance_hours"],bins=35,color=color,alpha=0.75,edgecolor=DARK)
            ax.set_xlabel("Hours",color=WHITE,fontsize=8)
        elif rkey=="warehouse_demand":
            mo=df6.groupby("month")["occupancy_pct"].mean()
            ml=["J","F","M","A","M","J","J","A","S","O","N","D"]
            ax.bar(ml,mo.reindex(range(1,13)).fillna(0)*100,color=color,edgecolor=DARK,alpha=0.85)
            ax.set_ylabel("Occupancy %",color=WHITE,fontsize=8)
        elif rkey=="freight_cost":
            rts=df7.groupby("route")["freight_cost_kwd"].mean().sort_values()
            ax.barh([r.split("-")[1][:8] for r in rts.index],rts.values/1000,color=color,edgecolor=DARK,alpha=0.85)
            ax.set_xlabel("Avg Cost (K KWD)",color=WHITE,fontsize=8)
        else:
            fi=dict(sorted(results[rkey]["feature_importance"].items(),key=lambda x:x[1])[-7:])
            ax.barh(list(fi.keys()),list(fi.values()),color=color,edgecolor=DARK)
        ax.set_title(f"{title}\n{m}={s:.3f}",color=GOLD,fontsize=10)
        ax.tick_params(colors=WHITE,labelsize=7); ax.spines[["top","right"]].set_visible(False)

ax9=fig.add_subplot(gs[3,:2]); ax9.set_facecolor("#111827")
fi9=dict(sorted(results["supply_chain"]["feature_importance"].items(),key=lambda x:x[1]))
c9=[RED if v>0.10 else ORANGE if v>0.05 else TEAL for v in fi9.values()]
ax9.barh(list(fi9.keys()),list(fi9.values()),color=c9,edgecolor=DARK)
ax9.set_title(f"Supply Chain Disruption Features\nAcc={results['supply_chain']['test_acc']:.3f}",color=GOLD,fontsize=11)
ax9.tick_params(colors=WHITE,labelsize=8); ax9.spines[["top","right"]].set_visible(False)

ax10=fig.add_subplot(gs[3,2:]); ax10.set_facecolor("#111827")
fi10=dict(sorted(results["halal_compliance"]["feature_importance"].items(),key=lambda x:x[1])[-10:])
ax10.barh(list(fi10.keys()),list(fi10.values()),color=GREEN,edgecolor=DARK,alpha=0.85)
ax10.set_title(f"Halal Compliance Features\nAcc={results['halal_compliance']['test_acc']:.3f}",color=GOLD,fontsize=11)
ax10.tick_params(colors=WHITE,labelsize=8); ax10.spines[["top","right"]].set_visible(False)

ax11=fig.add_subplot(gs[4,:3]); ax11.set_facecolor("#111827")
matrix=[]
for key in results:
    r=results[key]
    row=[r["all_scores"].get("RandomForest",0),r["all_scores"].get("GradientBoosting",0),
         r["all_scores"].get("ExtraTrees",0),r["all_scores"].get("LogisticRegression",r["all_scores"].get("Ridge",0)),
         r["all_scores"].get("DecisionTree",0)]
    matrix.append([max(0.0,float(v)) for v in row])
matrix=np.array(matrix)
im=ax11.imshow(matrix,cmap="YlGn",aspect="auto",vmin=0.3,vmax=1.0)
for i in range(10):
    for j in range(5):
        ax11.text(j,i,f"{matrix[i,j]:.2f}",ha="center",va="center",fontsize=8,color="black" if matrix[i,j]>0.65 else WHITE)
ax11.set_xticks(range(5)); ax11.set_xticklabels(["RF","GB","ET","LR","DT"],color=WHITE,fontsize=9)
ax11.set_yticks(range(10)); ax11.set_yticklabels(short,color=WHITE,fontsize=8)
ax11.set_title("AutoML Algorithm Competition",color=GOLD,fontsize=12); plt.colorbar(im,ax=ax11,fraction=0.03)

ax12=fig.add_subplot(gs[4,3]); ax12.set_facecolor("#111827"); ax12.axis("off")
lines=[("GCC LOGISTICS AI",GOLD,12,True),("10 Models Trained",WHITE,10,True),("",WHITE,8,False),("Scores:",WHITE,9,True)]
for key,r in results.items():
    s=r.get("test_r2",r.get("test_acc",0)); m="R²" if r["type"]=="regression" else "Ac"
    c=GREEN if s>=0.8 else ORANGE if s>=0.5 else RED
    lines.append((f"{m}={s:.3f} {r['task'][:22]}",c,7.5,False))
y_pos=0.97
for txt,col,sz,bold in lines:
    ax12.text(0.03,y_pos,txt,transform=ax12.transAxes,fontsize=sz,color=col,fontweight="bold" if bold else "normal",va="top"); y_pos-=0.065

plt.savefig(f"{OUT}/gcc_logistics_ai_dashboard.png",dpi=150,bbox_inches="tight",facecolor=DARK,edgecolor="none")
plt.close(); print("  ✓ Dashboard saved")

print("\nSaving models...")
for name,model in models.items(): joblib.dump(model,f"{OUT}/model_{name}.pkl")
with open(f"{OUT}/automl_results.json","w") as f: json.dump(results,f,indent=2)
readme="# GCC Logistics & Supply Chain AI\n**AgenThink | Kuwait City**\n\n| # | Model | Type | Score |\n|---|-------|------|-------|\n"
for i,(key,r) in enumerate(results.items(),1):
    s=r.get("test_r2",r.get("test_acc",0)); m="R²" if r["type"]=="regression" else "Accuracy"
    readme+=f"| {i} | {r['task']} | {r['type'].title()} | {m}: {s:.3f} |\n"
readme+="\n## License\nMIT\n"
with open(f"{OUT}/README.md","w") as f: f.write(readme)

print("\n"+"="*65+"\n  LOGISTICS & SUPPLY CHAIN AI — FINAL REPORT\n"+"="*65)
for key,r in results.items():
    s=r.get("test_r2",r.get("test_acc",0)); m="R²  " if r["type"]=="regression" else "Acc "
    flag="✅" if s>=0.75 else "⚠️ " if s>=0.50 else "📈"
    print(f"  {r['task']:<38} {r['best_algo']:<20} {m} {s:.4f}  {flag}")
total=sum(1 for r in results.values() if r.get("test_r2",r.get("test_acc",0))>=0.75)
print(f"\n  {total}/10 models ≥75%  |  ✅ Ready for GitHub\n"+"="*65)
