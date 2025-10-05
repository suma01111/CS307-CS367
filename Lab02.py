# Plagiarism Detection using A* Search Algorithm
# This project detects similar or copied content between two text
# documents. It uses the A* Search Algorithm to find the best way
# to align sentences that sound alike or carry similar meaning.
#
# Idea:
#   - Each document is split into sentences.
#   - A* search tries to match sentences from both documents
#     in the most efficient way.
#   - Sentence similarity is measured using TF-IDF + Cosine similarity.
#
# Goal:
#   Identify which sentences are potentially plagiarized or very similar.


import heapq
import re

# Try importing required libraries safely
try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
except ImportError:
    print("⚠️ Error: sklearn not installed. Install using: pip install scikit-learn")
    exit(1)


# STEP 1: Read text files safely
def read_text_file(filename):
    """Read the content of a text file in a safe way."""
    try:
        with open(filename, 'r', encoding='utf-8') as f:
            return f.read()
    except FileNotFoundError:
        print(f"❌ File '{filename}' not found. Please check the path.")
        return ""
    except Exception as e:
        print(f"⚠️ Error reading {filename}: {e}")
        return ""


# STEP 2: Preprocess text before comparison
def preprocess_text(text):
    """Split text into sentences, remove noise, and normalize it."""
    if not text:
        return []
    
    # Split into sentences using punctuation marks
    sentences = re.split(r'[.!?]+', text)
    
    cleaned = []
    for sent in sentences:
        sent = sent.strip().lower()         # lowercase for uniformity
        sent = re.sub(r'\s+', ' ', sent)    # remove multiple spaces
        if len(sent) > 5:                   # ignore tiny or empty sentences
            cleaned.append(sent)
    
    return cleaned


# STEP 3: Sentence similarity using TF-IDF + Cosine Similarity
def calculate_similarity(sent1, sent2):
    """Measure how similar two sentences are (0 = no match, 1 = exact match)."""
    if not sent1 or not sent2:
        return 0.0
    
    try:
        vectorizer = TfidfVectorizer()
        vectors = vectorizer.fit_transform([sent1, sent2])
        similarity = cosine_similarity(vectors[0:1], vectors[1:2])[0][0]
        return float(similarity)
    except Exception:
        # Sometimes sentences have no overlapping words
        return 0.0


# STEP 4: Heuristic Function for A* Search
def heuristic(i, j, len_source, len_target):
    """Estimate how far we are from aligning all sentences."""
    remaining = (len_source - i) + (len_target - j)
    return remaining * 0.5  # assume average cost for each remaining match

# STEP 5: A* Search - The Core Algorithm

def astar_align(source_sents, target_sents):
    """
    Use A* search to align sentences between two documents.
    Each state represents which sentences are currently matched.
    """
    n = len(source_sents)
    m = len(target_sents)
    
    if n == 0 or m == 0:
        return {'success': False, 'error': 'Empty document'}
    
    # Each element in the queue = (f_cost, g_cost, i, j, path)
    # f_cost = total estimated cost (g + heuristic)
    start = (0, 0, 0, 0, [])
    pq = [start]
    visited = set()
    skip_penalty = 1.0  # cost for skipping a sentence
    
    while pq:
        f_cost, g_cost, i, j, path = heapq.heappop(pq)
        
        #  Goal reached: All sentences from both sides processed
        if i == n and j == m:
            return {
                'success': True,
                'cost': g_cost,
                'path': path,
                'alignments': len([p for p in path if p[0] == 'align'])
            }
        
        state = (i, j)
        if state in visited:
            continue
        visited.add(state)
        
        # 1 Try aligning current sentence pairs
        if i < n and j < m:
            similarity = calculate_similarity(source_sents[i], target_sents[j])
            cost = 1 - similarity   # lower cost = more similar
            new_g = g_cost + cost
            new_h = heuristic(i + 1, j + 1, n, m)
            new_f = new_g + new_h
            new_path = path + [('align', i, j, similarity)]
            heapq.heappush(pq, (new_f, new_g, i + 1, j + 1, new_path))
        
        # 2️ Option to skip a source sentence
        if i < n:
            new_g = g_cost + skip_penalty
            new_h = heuristic(i + 1, j, n, m)
            new_f = new_g + new_h
            new_path = path + [('skip_source', i, -1, 0)]
            heapq.heappush(pq, (new_f, new_g, i + 1, j, new_path))
        
        # 3️ Option to skip a target sentence
        if j < m:
            new_g = g_cost + skip_penalty
            new_h = heuristic(i, j + 1, n, m)
            new_f = new_g + new_h
            new_path = path + [('skip_target', -1, j, 0)]
            heapq.heappush(pq, (new_f, new_g, i, j + 1, new_path))
    
    # If we exit the loop, no valid alignment was found
    return {'success': False, 'error': 'No path found'}


# STEP 6: Detect plagiarism using sentence alignment results

def detect_plagiarism(source_file, target_file, threshold=0.7):
    """Compare two files and detect highly similar sentence pairs."""
    
    print(f"📂 Reading source file: {source_file}")
    source_text = read_text_file(source_file)
    
    print(f"📂 Reading target file: {target_file}")
    target_text = read_text_file(target_file)
    
    # If file reading failed
    if not source_text or not target_text:
        print(" Could not read one or both files.")
        return None
    
    print("\n🧹 Preprocessing texts...")
    source_sents = preprocess_text(source_text)
    target_sents = preprocess_text(target_text)
    
    print(f" Source sentences: {len(source_sents)}")
    print(f" Target sentences: {len(target_sents)}")
    
    if not source_sents or not target_sents:
        print(" No valid sentences found.")
        return None
    
    print("\n🔍 Running A* search for alignment...")
    result = astar_align(source_sents, target_sents)
    
    if not result['success']:
        print(f" Alignment failed: {result.get('error', 'Unknown error')}")
        return None
    
    print(f"\n Alignment complete!")
    print(f" Total cost: {result['cost']:.2f}")
    print(f"Alignments found: {result['alignments']}")
    
    # Collect pairs that cross the similarity threshold
    plagiarized = []
    for action, i, j, sim in result['path']:
        if action == 'align' and sim >= threshold:
            source_snippet = source_sents[i] if i < len(source_sents) else ""
            target_snippet = target_sents[j] if j < len(target_sents) else ""
            plagiarized.append({
                'source_idx': i,
                'target_idx': j,
                'similarity': sim,
                'source': source_snippet[:80] + ('...' if len(source_snippet) > 80 else ''),
                'target': target_snippet[:80] + ('...' if len(target_snippet) > 80 else '')
            })
    
    print(f"\n⚡ Potential plagiarism detected: {len(plagiarized)} pairs")
    print(f"(Threshold used: {threshold})")
    
    if plagiarized:
        print("\n🔎 Top suspicious pairs:")
        for idx, pair in enumerate(plagiarized[:5]):
            print(f"\n{idx+1}. Similarity: {pair['similarity']:.2%}")
            print(f"    Source [{pair['source_idx']}]: {pair['source']}")
            print(f"    Target [{pair['target_idx']}]: {pair['target']}")
    else:
        print("\n🎉 No significant plagiarism detected.")
    
    return plagiarized


# STEP 7: Run a few test cases
if __name__ == "__main__":
    print("="*60)
    print(" Plagiarism Detection using A* Search Algorithm")
    print("="*60)
    
    # Case 1: Identical documents
    print("\nTEST CASE 1: Identical Documents")
    print("-"*60)
    detect_plagiarism('test_identical_source.txt', 'test_identical_target.txt', threshold=0.9)
    
    # Case 2: Slightly modified document
    print("\n\nTEST CASE 2: Slightly Modified Document")
    print("-"*60)
    detect_plagiarism('test_modified_source.txt', 'test_modified_target.txt', threshold=0.5)
    
    # Case 3: Completely different documents
    print("\n\nTEST CASE 3: Completely Different Documents")
    print("-"*60)
    detect_plagiarism('test_different_source.txt', 'test_different_target.txt', threshold=0.5)
    
    # Case 4: Partial overlap between two documents
    print("\n\nTEST CASE 4: Partial Overlap")
    print("-"*60)
    detect_plagiarism('test_overlap_source.txt', 'test_overlap_target.txt', threshold=0.6)


"""============================================================
Plagiarism Detection using A* Search
============================================================

TEST CASE 1: Identical Documents
------------------------------------------------------------
Reading source file: test_identical_source.txt
Reading target file: test_identical_target.txt

Preprocessing texts...
Source sentences: 56
Target sentences: 56

Running A* search for alignment...

Alignment complete!
Total cost: -0.00
Alignments found: 56

Potential plagiarism detected: 56 pairs
(Similarity threshold: 0.9)

Top suspicious pairs:

1. Similarity: 100.00%
   Source [0]: artificial intelligence has become one of the most transformative technologies o...
   Target [0]: artificial intelligence has become one of the most transformative technologies o...

2. Similarity: 100.00%
   Source [1]: machine learning algorithms enable computers to learn from data without explicit...
   Target [1]: machine learning algorithms enable computers to learn from data without explicit...

3. Similarity: 100.00%
   Source [2]: deep learning, a subset of machine learning, uses neural networks with multiple ...
   Target [2]: deep learning, a subset of machine learning, uses neural networks with multiple ...

4. Similarity: 100.00%
   Source [3]: these technologies are being applied across various domains including healthcare...
   Target [3]: these technologies are being applied across various domains including healthcare...

5. Similarity: 100.00%
   Source [4]: natural language processing allows computers to understand and generate human la...
   Target [4]: natural language processing allows computers to understand and generate human la...


TEST CASE 2: Slightly Modified Document
------------------------------------------------------------
Reading source file: test_modified_source.txt
Reading target file: test_modified_target.txt

Preprocessing texts...
Source sentences: 42
Target sentences: 42

Running A* search for alignment...

Alignment complete!
Total cost: 31.54
Alignments found: 42

Potential plagiarism detected: 2 pairs
(Similarity threshold: 0.5)

Top suspicious pairs:

1. Similarity: 70.17%
   Source [32]: deep q-networks combine neural networks with q-learning
   Target [32]: neural q-networks merge deep learning with q-learning

2. Similarity: 75.23%
   Source [36]: variational autoencoders learn compressed representations of data
   Target [36]: compressed data representations learn through variational autoencoders


TEST CASE 3: Completely Different Documents
------------------------------------------------------------
Reading source file: test_different_source.txt
Reading target file: test_different_target.txt

Preprocessing texts...
Source sentences: 62
Target sentences: 63

Running A* search for alignment...

Alignment complete!
Total cost: 62.68
Alignments found: 62

Potential plagiarism detected: 0 pairs
(Similarity threshold: 0.5)

No significant plagiarism detected


TEST CASE 4: Partial Overlap
------------------------------------------------------------
Reading source file: test_overlap_source.txt
Reading target file: test_overlap_target.txt

Preprocessing texts...
Source sentences: 45
Target sentences: 45

Running A* search for alignment...

Alignment complete!
Total cost: 44.36
Alignments found: 45

Potential plagiarism detected: 0 pairs
(Similarity threshold: 0.6)

No significant plagiarism detected"""