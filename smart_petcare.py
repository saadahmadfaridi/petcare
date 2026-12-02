#!/usr/bin/env python3
"""
SMART PETCARE - An Advanced DSA-Based Pet Care Management & Recommendation System
MCA | Data Structures & Algorithms Project

Eight DSA engines, each matched to a real problem (see presentation slide 4):

    1. Hash Map          - O(1) average lookup of pet / product / provider IDs
    2. Priority Queue    - max-heap for the emergency veterinary queue
    3. Graph + Dijkstra  - best pet-to-provider route
    4. Trie              - search autocomplete
    5. Heap (Top-K)      - product ranking, O(n log K)
    6. Segment Tree      - stock / price range queries, O(log n)
    7. BFS / DFS         - explore the provider network
    8. Greedy + Scoring  - fast provider recommendation

Run the demo:   python smart_petcare.py
"""

import heapq


# ==========================================================================
# 1. HASH MAP (separate chaining) - pet, product and provider records
# ==========================================================================
class HashMap:
    """A small hash map written from scratch. Average O(1) put/get/remove."""

    def __init__(self, capacity=16):
        self.capacity = capacity
        self.size = 0
        self.buckets = [[] for _ in range(capacity)]

    def _index(self, key):
        return hash(key) % self.capacity

    def put(self, key, value):
        bucket = self.buckets[self._index(key)]
        for i, (k, _) in enumerate(bucket):
            if k == key:
                bucket[i] = (key, value)
                return
        bucket.append((key, value))
        self.size += 1
        if self.size > 0.75 * self.capacity:      # keep load factor low
            self._resize()

    def get(self, key, default=None):
        for k, v in self.buckets[self._index(key)]:
            if k == key:
                return v
        return default

    def remove(self, key):
        bucket = self.buckets[self._index(key)]
        for i, (k, _) in enumerate(bucket):
            if k == key:
                del bucket[i]
                self.size -= 1
                return True
        return False

    def _resize(self):
        old = [item for bucket in self.buckets for item in bucket]
        self.capacity *= 2
        self.buckets = [[] for _ in range(self.capacity)]
        self.size = 0
        for k, v in old:
            self.put(k, v)

    def __len__(self):
        return self.size


# ==========================================================================
# 2. PRIORITY QUEUE (max-heap) - emergency veterinary queue
# ==========================================================================
class MaxHeap:
    """Array-based max-heap. Push O(log n), pop O(log n), peek O(1)."""

    def __init__(self):
        self.data = []

    def __len__(self):
        return len(self.data)

    def peek(self):
        return self.data[0] if self.data else None

    def push(self, item):
        self.data.append(item)
        i = len(self.data) - 1
        while i > 0:                                   # sift up
            parent = (i - 1) // 2
            if self.data[parent] >= self.data[i]:
                break
            self.data[parent], self.data[i] = self.data[i], self.data[parent]
            i = parent

    def pop(self):
        if not self.data:
            return None
        top = self.data[0]
        last = self.data.pop()
        if self.data:
            self.data[0] = last
            i, n = 0, len(self.data)
            while True:                                # sift down
                left, right, largest = 2 * i + 1, 2 * i + 2, i
                if left < n and self.data[left] > self.data[largest]:
                    largest = left
                if right < n and self.data[right] > self.data[largest]:
                    largest = right
                if largest == i:
                    break
                self.data[i], self.data[largest] = self.data[largest], self.data[i]
                i = largest
        return top


class EmergencyQueue:
    """
    Score = urgency + pet age + symptoms + waiting time.

    Fairness (anti-starvation): waiting time slowly raises priority.
    Effective priority = base + RATE * (now - arrival)
                       = (base - RATE * arrival) + RATE * now
    The "RATE * now" part is the same for every case, so the heap can be
    ordered by the static key (base - RATE * arrival). Waiting cases therefore
    overtake newer ones of equal base score, without ever re-building the heap.
    """

    URGENCY = {"critical": 100, "severe": 70, "moderate": 40, "routine": 10}
    WAIT_RATE = 0.5          # priority points gained per minute of waiting

    def __init__(self):
        self.heap = MaxHeap()
        self._counter = 0    # tie-breaker: first come, first served

    def base_score(self, urgency, pet_age, symptoms):
        score = self.URGENCY[urgency]
        if pet_age >= 8 or pet_age <= 1:             # senior pets and puppies/kittens
            score += 10
        score += 5 * len(symptoms)
        return score

    def add_case(self, pet_name, urgency, pet_age, symptoms, arrival_time):
        base = self.base_score(urgency, pet_age, symptoms)
        key = base - self.WAIT_RATE * arrival_time
        self._counter += 1
        case = {"pet": pet_name, "urgency": urgency, "base": base,
                "arrival": arrival_time}
        self.heap.push((key, -self._counter, case))   # O(log n)

    def serve_next(self, now):
        item = self.heap.pop()                        # O(log n)
        if item is None:
            return None
        case = item[2]
        case["waited"] = now - case["arrival"]
        case["priority_now"] = round(case["base"] + self.WAIT_RATE * case["waited"], 1)
        return case

    def peek(self):
        item = self.heap.peek()                       # O(1)
        return item[2] if item else None

    def __len__(self):
        return len(self.heap)


# ==========================================================================
# 3. WEIGHTED GRAPH + DIJKSTRA - smart provider matching
# ==========================================================================
class ProviderGraph:
    """Owners, vets, clinics and groomers are nodes; edge weight = km / cost."""

    def __init__(self):
        self.adj = {}        # node -> list of (neighbour, weight)
        self.kind = {}       # node -> "owner" / "vet" / "clinic" / "groomer"

    def add_node(self, name, kind):
        self.adj.setdefault(name, [])
        self.kind[name] = kind

    def add_edge(self, a, b, weight):
        self.adj[a].append((b, weight))
        self.adj[b].append((a, weight))

    def dijkstra(self, source):
        """Lowest cost to every node. O((V + E) log V), non-negative weights."""
        dist = {node: float("inf") for node in self.adj}
        prev = {}
        dist[source] = 0
        pq = [(0, source)]
        while pq:
            d, u = heapq.heappop(pq)
            if d > dist[u]:
                continue
            for v, w in self.adj[u]:
                nd = d + w
                if nd < dist[v]:
                    dist[v] = nd
                    prev[v] = u
                    heapq.heappush(pq, (nd, v))
        return dist, prev

    @staticmethod
    def path_to(prev, source, target):
        path = [target]
        while path[-1] != source:
            path.append(prev[path[-1]])
        return path[::-1]

    # ---- 7. BFS / DFS : explore the provider network ----------------------
    def bfs(self, start):
        """Level by level: providers reachable with the fewest hops. O(V+E)."""
        seen, order, queue = {start}, [], [start]
        while queue:
            u = queue.pop(0)
            order.append(u)
            for v, _ in self.adj[u]:
                if v not in seen:
                    seen.add(v)
                    queue.append(v)
        return order

    def dfs(self, start):
        """Go deep first: follows one referral chain to its end. O(V+E)."""
        seen, order = set(), []

        def visit(u):
            seen.add(u)
            order.append(u)
            for v, _ in self.adj[u]:
                if v not in seen:
                    visit(v)

        visit(start)
        return order


# ==========================================================================
# 8. GREEDY + SCORING - fast provider recommendation
# ==========================================================================
def recommend_provider(graph, owner, providers, need, urgent=False):
    """
    Greedy: pick the provider with the best score. O(n) after Dijkstra.
    providers = {name: {"specialty": [...], "available": bool}}
    Returns (best_name, score, reasons) so the result is explainable.
    """
    dist, prev = graph.dijkstra(owner)
    best = None
    for name, info in providers.items():
        if not info["available"] or dist[name] == float("inf"):
            continue
        distance_score = 1 / (1 + dist[name])             # nearer is better
        specialty_score = 1.0 if need in info["specialty"] else 0.2
        # when urgent, distance matters more than specialty
        weights = (0.6, 0.4) if urgent else (0.4, 0.6)
        score = weights[0] * distance_score + weights[1] * specialty_score
        if best is None or score > best[1]:
            reasons = [f"{dist[name]} km away",
                       "matches specialty" if specialty_score == 1.0 else "general provider",
                       "available now"]
            best = (name, round(score, 3), reasons, ProviderGraph.path_to(prev, owner, name))
    return best


# ==========================================================================
# 4. TRIE - fast autocomplete
# ==========================================================================
class TrieNode:
    def __init__(self):
        self.children = {}
        self.is_end = False


class Trie:
    """Insert O(L). Autocomplete O(L + output), no scan of every name."""

    def __init__(self):
        self.root = TrieNode()

    def insert(self, word):
        node = self.root
        for ch in word.lower():
            node = node.children.setdefault(ch, TrieNode())
        node.is_end = True

    def autocomplete(self, prefix, limit=5):
        node = self.root
        for ch in prefix.lower():
            if ch not in node.children:
                return []
            node = node.children[ch]
        results = []

        def collect(n, path):
            if len(results) >= limit:
                return
            if n.is_end:
                results.append(prefix.lower() + path)
            for ch in sorted(n.children):
                collect(n.children[ch], path + ch)

        collect(node, "")
        return results


# ==========================================================================
# 5. HEAP TOP-K - intelligent product recommendation
# ==========================================================================
WEIGHTS = {"relevance": 0.35, "rating": 0.25, "price_fit": 0.20, "availability": 0.20}


def product_score(p, budget):
    """Weighted ranking score (35% / 25% / 20% / 20%), every part is 0..1."""
    price_fit = 1.0 if p["price"] <= budget else 0.0
    if price_fit:
        price_fit = 0.5 + 0.5 * (p["price"] / budget)    # close to budget is a better fit
    parts = {
        "relevance": p["relevance"],
        "rating": p["rating"] / 5,
        "price_fit": price_fit,
        "availability": 1.0 if p["stock"] > 0 else 0.0,
    }
    return sum(WEIGHTS[k] * v for k, v in parts.items()), parts


def top_k_products(products, budget, k=3):
    """
    Filter first (shrinks the candidate set), then keep only the K best using
    a min-heap of size K. O(n log K) instead of an O(n log n) full sort.
    """
    candidates = [p for p in products if p["price"] <= budget and p["stock"] > 0]
    heap = []                                             # min-heap of size <= k
    for p in candidates:
        score, parts = product_score(p, budget)
        item = (score, p["id"], p, parts)
        if len(heap) < k:
            heapq.heappush(heap, item)
        elif score > heap[0][0]:
            heapq.heapreplace(heap, item)
    return sorted(heap, reverse=True)


# ==========================================================================
# 6. SEGMENT TREE - dynamic inventory and price analytics
# ==========================================================================
class SegmentTree:
    """
    Node = total stock in a price band. A sale updates only its path to the
    root. Point update and range query are both O(log n).
    """

    def __init__(self, values):
        self.n = len(values)
        self.tree = [0] * (2 * self.n)
        for i, v in enumerate(values):                    # build bottom-up, O(n)
            self.tree[self.n + i] = v
        for i in range(self.n - 1, 0, -1):
            self.tree[i] = self.tree[2 * i] + self.tree[2 * i + 1]

    def update(self, index, delta):
        i = index + self.n
        self.tree[i] += delta
        while i > 1:
            i //= 2
            self.tree[i] = self.tree[2 * i] + self.tree[2 * i + 1]

    def query(self, left, right):
        """Sum of bands left..right (inclusive)."""
        result = 0
        l, r = left + self.n, right + self.n + 1
        while l < r:
            if l & 1:
                result += self.tree[l]
                l += 1
            if r & 1:
                r -= 1
                result += self.tree[r]
            l //= 2
            r //= 2
        return result


PRICE_BANDS = ["Rs 0-500", "Rs 500-1k", "Rs 1k-2k", "Rs 2k+"]


# ==========================================================================
# DEMO - end-to-end real-time scenario (presentation slide 10)
# ==========================================================================
def heading(text):
    print("\n" + "=" * 64)
    print(text)
    print("=" * 64)


def main():
    # ---- Data layer -------------------------------------------------------
    pets = HashMap()
    pets.put("P101", {"name": "Bruno", "breed": "Labrador", "age": 2})
    pets.put("P102", {"name": "Misty", "breed": "Persian cat", "age": 9})
    pets.put("P103", {"name": "Coco", "breed": "Beagle", "age": 5})
    pets.put("P104", {"name": "Tiger", "breed": "Labrador", "age": 1})

    products = [
        {"id": "F1", "name": "Labrador Adult Dry Food 3kg", "price": 1800, "rating": 4.6, "stock": 12, "relevance": 0.95},
        {"id": "F2", "name": "Premium Labrador Food 5kg",   "price": 2600, "rating": 4.8, "stock": 5,  "relevance": 0.95},
        {"id": "F3", "name": "All-Breed Puppy Food 2kg",    "price": 900,  "rating": 4.1, "stock": 20, "relevance": 0.60},
        {"id": "F4", "name": "Labrador Joint Care Food 3kg", "price": 1950, "rating": 4.4, "stock": 7,  "relevance": 0.90},
        {"id": "F5", "name": "Grain-Free Dog Food 3kg",     "price": 1500, "rating": 4.3, "stock": 0,  "relevance": 0.80},
        {"id": "F6", "name": "Dog Treat Pack",              "price": 350,  "rating": 4.0, "stock": 40, "relevance": 0.40},
    ]

    # ---- 4. Trie: autocomplete -------------------------------------------
    heading("STEP 1 - Trie: suggestions while typing")
    trie = Trie()
    for word in ["Labrador", "Labrador food", "Labrador grooming", "Persian cat",
                 "Pet sitting", "Pet shop", "Puppy vaccine", "Golden retriever"]:
        trie.insert(word)
    for query in ["lab", "pe", "pu"]:
        print(f"  '{query}' -> {trie.autocomplete(query)}")

    # ---- 1. Hash Map: fast lookup ----------------------------------------
    heading("STEP 2 - Hash Map: O(1) average pet lookup")
    print("  P101 ->", pets.get("P101"))

    # ---- 2. Priority queue: emergency ------------------------------------
    heading("STEP 3 - Priority Queue (max-heap): emergency cases")
    eq = EmergencyQueue()
    eq.add_case("Routine vaccine (Coco)", "routine", 5, [], arrival_time=0)
    eq.add_case("Senior fever (Misty)", "moderate", 9, ["fever", "weak"], arrival_time=5)
    eq.add_case("Injury (Tiger)", "severe", 1, ["bleeding"], arrival_time=10)
    eq.add_case("Breathing trouble (Bruno)", "critical", 2, ["breathing", "collapse"], arrival_time=12)
    print("  Next to serve (peek):", eq.peek()["pet"])
    now = 15
    while len(eq):
        case = eq.serve_next(now)
        print(f"  Serve -> {case['pet']:<28} base={case['base']:<4} waited={case['waited']:>2} min  priority={case['priority_now']}")

    # ---- 3. Graph + Dijkstra, 8. Greedy scoring --------------------------
    heading("STEP 4 - Weighted graph + Dijkstra: provider matching")
    g = ProviderGraph()
    for name, kind in [("Owner", "owner"), ("Vet A", "vet"), ("Vet B", "vet"),
                       ("Clinic C", "clinic"), ("Groomer D", "groomer")]:
        g.add_node(name, kind)
    g.add_edge("Owner", "Vet A", 2)
    g.add_edge("Owner", "Clinic C", 4)
    g.add_edge("Owner", "Vet B", 2.5)
    g.add_edge("Vet A", "Clinic C", 1)
    g.add_edge("Vet B", "Groomer D", 3)

    dist, _ = g.dijkstra("Owner")
    print("  Lowest cost from Owner:", {k: v for k, v in dist.items() if k != "Owner"})

    providers = {
        "Vet A":     {"specialty": ["general"], "available": True},
        "Vet B":     {"specialty": ["surgery", "emergency"], "available": True},
        "Clinic C":  {"specialty": ["vaccination"], "available": True},
        "Groomer D": {"specialty": ["grooming"], "available": True},
    }
    name, score, reasons, path = recommend_provider(g, "Owner", providers, need="emergency", urgent=True)
    print(f"  Best match: {name} (score {score}) via {' -> '.join(path)}")
    print("  Why this vet?", "; ".join(reasons))

    print("  BFS network :", g.bfs("Owner"))
    print("  DFS network :", g.dfs("Owner"))

    # ---- 5. Heap Top-K ----------------------------------------------------
    heading("STEP 5 - Heap Top-K: best food for a 2-year-old Labrador under Rs 2,000")
    for rank, (score, pid, p, parts) in enumerate(top_k_products(products, budget=2000, k=3), 1):
        why = ", ".join(f"{k} {v:.2f}" for k, v in parts.items())
        print(f"  #{rank} {p['name']:<30} Rs {p['price']:<5} score {score:.3f}")
        print(f"      Why this product? {why}")

    # ---- 6. Segment tree --------------------------------------------------
    heading("STEP 6 - Segment Tree: live inventory analytics")
    stock_by_band = [12, 8, 15, 6]                        # total stock per price band
    st = SegmentTree(stock_by_band)
    print("  Stock per band :", dict(zip(PRICE_BANDS, stock_by_band)))
    print("  Stock between Rs 500 and Rs 2,000 :", st.query(1, 2))
    st.update(2, -3)                                      # 3 items sold in Rs 1k-2k band
    print("  After selling 3 items in Rs 1k-2k  :", st.query(1, 2))
    print("  Total stock in catalogue           :", st.query(0, 3))

    heading("DASHBOARD - results explained by every engine above")
    print("  Urgent cases are served first, nearby providers are matched by Dijkstra,")
    print("  products are ranked by Top-K and stock is tracked live with a segment tree.")


if __name__ == "__main__":
    main()
