import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
PAL=["#257de0","#f47230","#00b894","#f2a600","#ee7fac","#008a17","#6a4ce2","#ec4647"]; INK="#191919"
def box(ax,x,y,w,h,t,c,fs=9,tc="white"):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.02,rounding_size=0.08",fc=c,ec="none"))
    ax.text(x+w/2,y+h/2,t,ha="center",va="center",fontsize=fs,color=tc,fontweight="bold",linespacing=1.3)
def arr(ax,x1,y1,x2,y2):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle="-|>",mutation_scale=14,lw=1.6,color="#666666"))
# stacking
fig,ax=plt.subplots(figsize=(10,4.2)); ax.set_xlim(0,10); ax.set_ylim(0,4.2); ax.axis("off")
box(ax,0.1,1.6,1.7,1.0,"Training data\n291 patients\n16 features",PAL[0])
bm=[("Logistic Regression\n(tuned, C=0.5)",3.2),("Random Forest\n(tuned, 400 trees)",1.9),("Gradient Boosting\n(tuned, depth 2)",0.6)]
for t,y in bm:
    box(ax,3.0,y,2.3,0.9,t,PAL[2]); arr(ax,1.9,2.1,2.95,y+.45)
for t,y in bm:
    arr(ax,5.4,y+.45,6.25,2.1)
box(ax,6.3,1.55,1.7,1.1,"Meta-classifier\nLogistic Regression\n(learns weights)",PAL[1])
arr(ax,8.1,2.1,8.6,2.1)
box(ax,8.65,1.6,1.25,1.0,"Final\nprediction\n+ probability",PAL[6])
ax.text(3.0,0.25,"Level 0: base models (each outputs P(recurrence), 5-fold out-of-fold)",fontsize=8,color="#666666")
ax.text(6.3,3.05,"Level 1: combines the 3 probabilities",fontsize=8,color="#666666")
ax.set_title("Stacking meta-classifier architecture",fontweight="bold",loc="left",color=INK)
fig.savefig("fig/it12_stacking_architecture.png",dpi=200,bbox_inches="tight",facecolor="white"); plt.close(fig)
# workflow
fig,ax=plt.subplots(figsize=(11,3.0)); ax.set_xlim(0,11); ax.set_ylim(0,3); ax.axis("off")
steps=[("1  Input\nPatient JSON\n(16 fields)",PAL[0]),("2  API request\nPostman\nPOST /predict",PAL[6]),("3  EC2 backend\nGunicorn + Flask\nvalidates input",PAL[1]),("4  ML model\nmodel.joblib\n(Random Forest)",PAL[2]),("5  Prediction\nlabel, probability,\nrisk tier",PAL[3]),("6  API response\nJSON shown\nin Postman",PAL[7])]
for i,(t,c) in enumerate(steps):
    x=0.1+i*1.8; box(ax,x,0.9,1.5,1.3,t,c,fs=8.5,tc="white" if c!=PAL[3] else INK)
    if i<5: arr(ax,x+1.55,1.55,x+1.78,1.55)
ax.text(5.5,0.35,"AWS EC2 (Ubuntu 24.04, t3.micro): steps 3-5 run on the server, port 5000 open in the security group",ha="center",fontsize=8.5,color="#666666")
ax.set_title("End-to-end workflow",fontweight="bold",loc="left",color=INK)
fig.savefig("fig/it13_workflow.png",dpi=200,bbox_inches="tight",facecolor="white"); plt.close(fig)
