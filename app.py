import streamlit as st
import networkx as nx
import pandas as pd
import numpy as np
import time
from sklearn.ensemble import RandomForestRegressor
import plotly.graph_objects as go

# --- بيانات الفريق [cite: 161-165, 212-216] ---
TEAM_MEMBERS = [
    "Ahmed Ataf Abdelkareem (ID: 22101274)",
    "Ali Adel Esmail (ID: 22100639)",
    "Mahmoud abdelnasser morsi (ID: 23101473)",
    "Youssef ahmed saad (ID: 23101507)",
    "Mohamed shawer (ID: 22101232)",
    "Ahmed Ibrahim (ID: 22100610)"
]

# --- 1. تمثيل البيانات (Cairo Graph) [cite: 234-242] ---
def get_cairo_network():
    G = nx.Graph()
    # إضافة المناطق كـ Nodes [cite: 239]
    coords = {
        "Maadi": (30.0, 31.2), "Nasr City": (30.1, 31.3), 
        "Heliopolis": (30.1, 31.35), "Zamalek": (30.05, 31.22),
        "Cairo Tower": (30.04, 31.22), "Hospital": (30.06, 31.25),
        "Giza": (29.98, 31.13), "Dokki": (30.03, 31.21)
    }
    for node, pos in coords.items():
        G.add_node(node, pos=pos)
    
    # إضافة الطرق كـ Edges [cite: 242]
    edges = [
        ("Maadi", "Nasr City", 15), ("Nasr City", "Heliopolis", 10),
        ("Heliopolis", "Zamalek", 20), ("Zamalek", "Cairo Tower", 2),
        ("Zamalek", "Hospital", 5), ("Maadi", "Zamalek", 12),
        ("Giza", "Dokki", 8), ("Dokki", "Zamalek", 6), ("Giza", "Maadi", 10)
    ]
    for u, v, w in edges:
        G.add_edge(u, v, weight=w)
    return G, coords

# --- 2. تنفيذ الخوارزميات (Algorithms Implementation) ---

# A* Heuristic: Euclidean Distance [cite: 247-249]
def heuristic(u, v, pos):
    (x1, y1) = pos[u]
    (x2, y2) = pos[v]
    return np.sqrt((x1 - x2)**2 + (y1 - y2)**2)

# DP for Road Maintenance (Knapsack Style with Backtracking) 
def solve_maintenance_dp(budget, roads):
    # roads: list of (name, cost, urgency)
    n = len(roads)
    # التأكد إن الميزانية رقم صحيح عشان الـ index
    budget = int(budget) 
    dp = np.zeros((n + 1, budget + 1))
    
    # بناء جدول الـ DP
    for i in range(1, n + 1):
        name, cost, urgency = roads[i-1]
        cost = int(cost)
        for w in range(budget + 1):
            if cost <= w:
                dp[i][w] = max(dp[i-1][w], dp[i-1][w-cost] + urgency)
            else:
                dp[i][w] = dp[i-1][w]
                
    # عملية الـ Backtracking لمعرفة الطرق اللي تم اختيارها
    selected_roads = []
    w = budget
    for i in range(n, 0, -1):
        # لو القيمة اتغيرت عن الصف اللي فوقه، يبقى الطريق ده تم اختياره
        if dp[i][w] != dp[i-1][w]:
            name, cost, urgency = roads[i-1]
            selected_roads.append(roads[i-1])
            w -= int(cost) # نخصم تكلفته من الميزانية المتبقية
            
    return dp[n][budget], selected_roads
# --- 3. واجهة المستخدم (Streamlit UI) [cite: 306] ---
st.set_page_config(page_title="Cairo Smart City", layout="wide")
st.title("🏙️ Smart City Transportation Optimization - Cairo")
st.sidebar.title("Team Information")
for member in TEAM_MEMBERS:
    st.sidebar.write(f"- {member}")

G, pos = get_cairo_network()

tab1, tab2, tab3, tab4 = st.tabs(["Shortest Path Race", "Infrastructure (MST)", "AI Traffic Forecast", "Maintenance DP"])

with tab1:
    st.header("🏁 Algorithm Race: Dijkstra vs A* [cite: 307]")
    col_a, col_b = st.columns(2)
    start = st.selectbox("Start Node", list(G.nodes()))
    end = st.selectbox("End Node", list(G.nodes()), index=1)
    
    if st.button("Start Race"):
        # Dijkstra [cite: 251]
        t1 = time.time()
        d_path = nx.dijkstra_path(G, start, end, weight='weight')
        d_time = time.time() - t1
        
        # A* [cite: 243]
        t2 = time.time()
        a_path = nx.astar_path(G, start, end, heuristic=lambda u, v: heuristic(u, v, pos), weight='weight')
        a_time = time.time() - t2
        
        st.write(f"**Dijkstra Result:** {d_time:.6f}s | Path: {' -> '.join(d_path)}")
        st.write(f"**A* Result:** {a_time:.6f}s | Path: {' -> '.join(a_path)}")

with tab2:
    st.header("🏗️ Network Design (MST) [cite: 263]")
    if st.button("Generate Optimized Network"):
        mst = nx.minimum_spanning_tree(G, weight='weight') # Kruskal/Prim [cite: 59]
        st.success("Minimum Spanning Tree calculated to minimize infrastructure costs.")
        st.write("Recommended Connections:", list(mst.edges()))

with tab3:
    st.header("🤖 AI Traffic Prediction (Bonus) [cite: 305]")
    # تدريب موديل بسيط للتوقع
    X = np.array([[8, 1], [14, 1], [18, 1], [22, 1]]) # Hour, Day
    y = np.array([0.2, 0.8, 0.9, 0.3]) # Traffic Level
    model = RandomForestRegressor().fit(X, y)
    
    hour = st.slider("Select Hour of Day", 0, 23, 17)
    prediction = model.predict([[hour, 1]])[0]
    st.metric("Predicted Congestion", f"{prediction*100:.1f}%")

with tab4:
    st.header("💰 Road Maintenance Optimization (DP) [cite: 283]")
    budget = st.number_input("Available Budget (Millions)", value=50)
    roads_data = [("Maadi Ring Road", 20, 90), ("Nasr St", 15, 70), ("Zamalek Bridge", 30, 95)]
    if st.button("Optimize Repairs"):
        max_urgency = solve_maintenance_dp(budget, roads_data)
        st.write(f"Maximum Priority Score Achieved: {max_urgency}")