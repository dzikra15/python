import json
import math
import os
import random
import re
import sys
from difflib import SequenceMatcher

import mysql.connector
import nltk
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize

for nltk_resource in ['punkt']:
    try:
        nltk.data.find(f'tokenizers/{nltk_resource}')
    except LookupError:
        nltk.download(nltk_resource, quiet=True)

stemmer = PorterStemmer()

DB_HOST = os.getenv('DB_HOST', '127.0.0.1')
DB_NAME = os.getenv('DB_NAME', 'chatbot_db')
DB_USER = os.getenv('DB_USER', 'root')
DB_PASS = os.getenv('DB_PASS', '')

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INTENTS_PATH = os.path.join(BASE_DIR, 'intents.json')
CATALOG_PATH = os.path.join(BASE_DIR, 'product_catalog.json')

with open(INTENTS_PATH, 'r', encoding='utf-8') as file:
    data = json.load(file)

if os.path.exists(CATALOG_PATH):
    with open(CATALOG_PATH, 'r', encoding='utf-8') as file:
        PRODUCT_CATALOG = json.load(file)
else:
    PRODUCT_CATALOG = []

STOPWORDS = {
    'ada', 'apakah', 'apa', 'yang', 'ini', 'itu', 'sudah', 'bisa', 'boleh',
    'masih', 'di', 'ke', 'ke', 'dari', 'dan', 'atau', 'saya', 'mau', 'ingin',
    'produk', 'barang', 'cari', 'tau', 'tahu', 'berapa', 'stok', 'stock',
    'tersedia', 'sedia', 'ready', 'habis', 'berapa', 'brp', 'mohon', 'tolong',
    'sih', 'ya', 'nih', 'aja', 'saja', 'kak', 'pak', 'bu', 'bang', 'sis',
}

GENERIC_CATEGORIES = {
    'rokok', 'minuman', 'teh', 'kopi', 'air', 'susu', 'snack', 'mie', 'mie', 'biskuit'
}

COMMON_TYPO_MAP = {
    'apkh': 'apakah',
    'apah': 'apa',
    'ap': 'apa',
    'ad': 'ada',
    'mndi': 'mandi',
    'mnndi': 'mandi',
    'mii': 'mie',
    'miie': 'mie',
    'mi': 'mie',
    'miee': 'mie',
    'miiie': 'mie',
    'sbun': 'sabun',
    'sbn': 'sabun',
    'sabu': 'sabun',
    'sabuun': 'sabun',
    'sabn': 'sabun',
    'gk': 'gak',
    'ngk': 'gak',
    'tdk': 'tidak',
    'tdk': 'tidak',
    'kak': 'kak',
    'kk': 'kak',
    'ya': 'ya',
    'yg': 'yang',
    'yng': 'yang',
    'nggak': 'gak',
    'gak': 'gak',
    'ga': 'gak',
    'ngga': 'gak',
    'nng': 'gak',
    'airr': 'air',
    'airrr': 'air',
    'minumm': 'minum',
    'mnm': 'minum',
    'minumh': 'minum',
    'minumx': 'minum',
    'rokokkk': 'rokok',
    'roko': 'rokok',
    'rok': 'rokok',
    'rokokk': 'rokok',
    'tehh': 'teh',
    'te': 'teh',
    'kopii': 'kopi',
    'kop': 'kopi',
    'smbako': 'sembako',
    'smbk': 'sembako',
    'pesen': 'pesan',
    'pesen2': 'pesan',
    'detergen': 'deterjen',
    'detergn': 'deterjen',
    'shamppo': 'shampoo',
    'sampo': 'shampoo',
    'back': 'black',
}

PRODUCT_TERM_SYNONYMS = {
    'sabun': ['sabun', 'soap', 'body', 'wash', 'bath'],
    'mandi': ['mandi', 'bath', 'body', 'wash', 'soap'],
    'shampoo': ['shampoo', 'sampo'],
    'deterjen': ['deterjen', 'detergen', 'cuci', 'bubuk', 'cair', 'softener'],
    'toothpaste': ['toothpaste', 'gigi', 'tooth'],
    'garam': ['garam', 'salt'],
    'gula': ['gula', 'sugar'],
    'tepung': ['tepung', 'terigu', 'flour'],
    'minyak': ['minyak', 'oil', 'fortune'],
    'beras': ['beras', 'rice'],
    'mie': ['mie', 'indomie', 'sedaap'],
    'teh': ['teh', 'tea', 'pucuk'],
    'kopi': ['kopi', 'coffee'],
    'rokok': ['rokok', 'kretek', 'magnum', 'marlboro', 'sampoerna', 'djarum', 'cigar'],
    'air': ['air', 'aqua', 'vit', 'mineral', 'botol'],
    'sprite': ['sprite', 'coke', 'cola', 'fanta'],
    'kuah': ['kuah', 'soto', 'soup', 'ayam bawang'],
    'sembako': ['sembako', 'beras', 'gula', 'garam', 'tepung', 'minyak', 'telur', 'margarin'],
}

GENERIC_QUERY_CATEGORIES = {
    'mie', 'indomie', 'sedaap',
    'rokok', 'air', 'teh', 'kopi', 'sprite',
    'sabun', 'shampoo', 'deterjen', 'sembako',
    'magnum', 'marlboro', 'sampoerna', 'djarum',
    'garam', 'gula', 'beras', 'minyak', 'susu',
}

CONVERSATION_PATTERNS = {
    'greeting': [r'\b(hai|halo|hallo|assalam|selamat pagi|selamat siang|selamat sore|selamat malam|hey|hi)\b'],
    'how_are_you': [r'\b(apa kabar|gimana kabar|bagaimana kabar|how are you|kabar)\b'],
    'who_are_you': [r'\b(siapa kamu|kamu siapa|anda siapa|siapa namamu|nama kamu)\b'],
    'help': [r'\b(bisa bantu apa|bisa bantu|tolong bantu|mau tanya apa|bisa tolong bantu|bisa bantuin|apa yang bisa kamu bantu)\b'],
    'thanks': [r'\b(terima kasih|makasih|thanks|terimakasih)\b'],
    'bye': [r'\b(selamat tinggal|bye|dadah|sampai jumpa|cukup|udah)\b'],
    'ask_price': [r'\b(harga|berapa harganya|harganya berapa|cek harga)\b'],
    'ask_recommendation': [r'\b(rekomendasi|saran|yang bagus|yang enak|yang paling laris|cari yang)\b'],
    'hungry': [r'\b(aku|saya|gue|gw).*(laper|lapar|laparr|mau makan|makan nih|makan ya|laper nih|lapar nih)\b', r'\b(laper|lapar|laparr|mau makan|makan nih|makan ya|laper nih|lapar nih)\b'],
    'thirsty': [r'\b(aku|saya|gue|gw).*(haus|kehausan|mau minum|minum nih|minum ya|haus nih)\b', r'\b(haus|kehausan|mau minum|minum nih|minum ya|haus nih)\b'],
}

ORDER_PATTERNS = [
    r'\b(mau|ingin|saya mau|saya ingin|bisa|boleh|silakan)\b.*\b(pesan|memesan|order|beli|ambil)\b',
    r'\b(pesan|memesan|order|beli|ambil)\b.*\b(brand|produk|barang|ini|itu|sama|dong|ga|gak|nggak|nih|ya)\b',
    r'\b(mau|ingin)\b.*\b(order|pesan|beli)\b',
    r'\b(beli|pesan|memesan|order|ambil)\b'
]


def normalize_text(text):
    text = (text or '').lower().strip()
    text = text.replace('’', "'").replace('“', '"').replace('”', '"')
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    words = text.split()
    corrected_words = []
    for word in words:
        if word in COMMON_TYPO_MAP:
            corrected_words.append(COMMON_TYPO_MAP[word])
        else:
            corrected_words.append(word)

    # additional normalization for repeated letters and casual chat patterns
    normalized_words = []
    for word in corrected_words:
        if len(word) > 3:
            word = re.sub(r'(.)\1{2,}', r'\1\1', word)
        normalized_words.append(word)

    text = ' '.join(normalized_words)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def tokenize(text):
    return word_tokenize(text)


def remove_stopwords(tokens):
    return [token for token in tokens if token not in STOPWORDS and len(token) > 1]


def stem_tokens(tokens):
    return [stemmer.stem(token) for token in tokens]


def preprocess(text):
    normalized = normalize_text(text)
    tokens = tokenize(normalized)
    cleaned = remove_stopwords(tokens)
    return stem_tokens(cleaned)


def build_vocabulary():
    vocab = set()
    for intent in data.get('intents', []):
        for pattern in intent.get('patterns', []):
            vocab.update(preprocess(pattern))
    for product in PRODUCT_CATALOG:
        for token in preprocess(product.get('name', '')):
            vocab.add(token)
    try:
        conn = mysql.connector.connect(host=DB_HOST, database=DB_NAME, user=DB_USER, password=DB_PASS, charset='utf8mb4')
        cursor = conn.cursor(dictionary=True)
        cursor.execute('SELECT name FROM products')
        for row in cursor.fetchall():
            for token in preprocess(row['name']):
                vocab.add(token)
        cursor.close()
        conn.close()
    except mysql.connector.Error:
        pass

    for key, values in PRODUCT_TERM_SYNONYMS.items():
        vocab.add(key)
        for value in values:
            vocab.add(value)

    for key, value in COMMON_TYPO_MAP.items():
        vocab.add(key)
        vocab.add(value)

    return vocab


VOCAB = build_vocabulary()


def typo_correction_tokens(tokens):
    corrected = []
    for token in tokens:
        if not token:
            continue
        if token in VOCAB or len(token) <= 2:
            corrected.append(token)
            continue
        if any(char.isdigit() for char in token):
            corrected.append(token)
            continue
        candidates = [candidate for candidate in VOCAB if len(candidate) >= 3]
        if not candidates:
            corrected.append(token)
            continue
        best = max(candidates, key=lambda candidate: SequenceMatcher(None, token, candidate).ratio())
        ratio = SequenceMatcher(None, token, best).ratio()
        corrected.append(best if ratio >= 0.55 else token)
    return corrected


def spell_check(tokens):
    corrected = []
    for token in tokens:
        if token.isdigit() or len(token) <= 2 or token in VOCAB:
            corrected.append(token)
            continue
        candidates = [candidate for candidate in VOCAB if len(candidate) >= 3]
        if not candidates:
            corrected.append(token)
            continue
        best = max(candidates, key=lambda candidate: SequenceMatcher(None, token, candidate).ratio())
        corrected.append(best if SequenceMatcher(None, token, best).ratio() >= 0.6 else token)
    return corrected


def cosine_similarity(vec_a, vec_b):
    if not vec_a or not vec_b:
        return 0.0
    terms = set(vec_a) | set(vec_b)
    dot = sum(vec_a.get(term, 0) * vec_b.get(term, 0) for term in terms)
    norm_a = math.sqrt(sum(v * v for v in vec_a.values()))
    norm_b = math.sqrt(sum(v * v for v in vec_b.values()))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def bag_of_words(tokens):
    counts = {}
    for token in tokens:
        counts[token] = counts.get(token, 0) + 1
    return counts


def detect_intent(user_text):
    user_tokens = preprocess(user_text)
    corrected_tokens = typo_correction_tokens(user_tokens)
    user_vec = bag_of_words(corrected_tokens)
    normalized_user = normalize_text(user_text)

    best_intent = None
    best_score = 0.0
    for intent in data.get('intents', []):
        pattern_scores = []
        for pattern in intent.get('patterns', []):
            pattern_tokens = preprocess(pattern)
            corrected_pattern_tokens = spell_check(pattern_tokens)
            pattern_vec = bag_of_words(corrected_pattern_tokens)
            token_score = cosine_similarity(user_vec, pattern_vec)
            text_score = SequenceMatcher(None, normalized_user, normalize_text(pattern)).ratio()
            pattern_scores.append((token_score * 0.7) + (text_score * 0.3))
        score = max(pattern_scores) if pattern_scores else 0.0
        if score > best_score:
            best_score = score
            best_intent = intent
    return best_intent, best_score


def detect_conversation_intent(user_text):
    normalized = normalize_text(user_text)
    for key, patterns in CONVERSATION_PATTERNS.items():
        if any(re.search(pattern, normalized) for pattern in patterns):
            if key == 'greeting':
                return 'Halo! Saya siap membantu cek produk, stok, jam operasional, dan pembayaran di Fairuz Mart.'
            if key == 'how_are_you':
                return 'Saya baik, terima kasih. Saya siap bantu Anda cek produk atau stok di Fairuz Mart.'
            if key == 'who_are_you':
                return 'Saya chatbot Fairuz Mart yang siap membantu cek produk, stok, jam operasional, dan pembayaran.'
            if key == 'help':
                return 'Tentu, saya bisa bantu. Coba sebutkan produk atau kebutuhan Anda, ya.'
            if key == 'thanks':
                return 'Sama-sama! Senang bisa membantu Anda.'
            if key == 'bye':
                return 'Terima kasih sudah menghubungi Fairuz Mart. Semoga harimu menyenangkan.'
            if key == 'ask_price':
                return 'Bisa. Silakan sebutkan nama produk yang ingin dicek harganya.'
            if key == 'ask_recommendation':
                return 'Tentu. Saya bisa bantu rekomendasikan produk yang sesuai kebutuhan Anda.'
            if key == 'hungry':
                return build_food_recommendation_response()
            if key == 'thirsty':
                return build_drink_recommendation_response()
    return None


def detect_order_intent(user_text):
    normalized = normalize_text(user_text)
    if not normalized:
        return None

    if any(keyword in normalized for keyword in ['stok', 'stock', 'tersedia', 'sedia', 'ready', 'habis']):
        return None

    if any(re.search(pattern, normalized) for pattern in ORDER_PATTERNS):
        return random.choice([
            'Tentu, saya siap membantu memesan. Silakan sebutkan nama produk yang ingin dipesan beserta jumlahnya ya.',
            'Siap, saya bantu mencatat pesanan Anda. Sebutkan produk yang ingin dipesan dan jumlahnya, ya.',
            'Bisa, silakan sebutkan produk yang ingin Anda pesan beserta jumlahnya.'
        ])
    return None


def fetch_products():
    try:
        conn = mysql.connector.connect(host=DB_HOST, database=DB_NAME, user=DB_USER, password=DB_PASS, charset='utf8mb4')
        cursor = conn.cursor(dictionary=True)
        cursor.execute('SELECT p.id, p.name, p.stock, p.category_id, c.name AS category_name FROM products p LEFT JOIN categories c ON c.id = p.category_id')
        rows = cursor.fetchall()
        cursor.close()
        conn.close()
        if rows:
            return rows
    except mysql.connector.Error:
        pass

    return PRODUCT_CATALOG


def split_product_queries(text):
    normalized = normalize_text(text)
    for separator in [',', ' dan ', ' atau ', ' and ', ' & ', ' sama ', ' plus ', ' dengan ', ' serta ', ' juga ']:
        normalized = normalized.replace(separator, '|')

    parts = [part.strip() for part in normalized.split('|')]
    cleaned = []
    for part in parts:
        part = re.sub(r'\b(apa|apakah|ada|stok|stock|sedia|tersedia|ready|habis|berapa|brp|barang|produk|ga|gak|nggak|nih|sih|ya)\b', ' ', part)
        part = re.sub(r'\s+', ' ', part).strip()
        if len(part) > 2:
            cleaned.append(part)

    if len(cleaned) == 1:
        # fallback: only add a very specific product term when the sentence is otherwise too generic
        known_words = ['indomie', 'sprite', 'magnum', 'gudang', 'garam', 'teh', 'kopi', 'minuman', 'snack']
        for word in known_words:
            if word in normalized and word not in cleaned[0].split():
                cleaned.append(word)

    # remove duplicated or generic fragments
    unique = []
    for item in cleaned:
        if item not in unique and len(item) > 2:
            unique.append(item)
    return unique


def correct_query_terms(query):
    query_text = normalize_text(query)
    if not query_text:
        return []

    tokens = preprocess(query_text)
    corrected_tokens = typo_correction_tokens(tokens)
    return [token for token in corrected_tokens if token]


def find_product_matches(query):
    query_terms = correct_query_terms(query)
    if not query_terms:
        return []

    normalized_query = normalize_text(query)
    query_tokens = set(query_terms)
    query_text = ' '.join(query_terms)
    synonym_hits = set()
    for term in query_terms:
        synonym_hits.update(PRODUCT_TERM_SYNONYMS.get(term, []))

    candidates = []
    for product in fetch_products():
        product_name = (product.get('name') or '').strip()
        product_text = normalize_text(product_name)
        product_tokens = set(preprocess(product_text))
        category_name = normalize_text(product.get('category_name') or '')

        overlap = len(query_tokens & product_tokens)
        similarity = SequenceMatcher(None, query_text, product_text).ratio()
        exact_substring = any(term in product_text for term in query_terms if len(term) > 2)
        alias_match = any(alias in product_text for alias in synonym_hits if len(alias) > 2)

        def term_matches(term):
            if term in product_tokens or term in product_text:
                return True
            return any(alias in product_text for alias in PRODUCT_TERM_SYNONYMS.get(term, []) if len(alias) > 2)

        if len(query_terms) > 1:
            if not all(term_matches(term) for term in query_terms):
                continue

        if any(keyword in normalized_query for keyword in ['mie', 'indomie', 'sedaap']):
            if category_name != 'makanan' and 'mie' not in product_text and 'indomie' not in product_text and 'sedaap' not in product_text:
                continue
        elif any(keyword in normalized_query for keyword in ['rokok', 'rok', 'kretek', 'magnum', 'marlboro', 'djarum', 'sampoerna', 'cigar']):
            if category_name != 'rokok':
                continue
        elif any(keyword in normalized_query for keyword in ['air', 'minum', 'mineral', 'minuman']):
            if category_name not in {'air minum', 'minuman'}:
                continue

        if not overlap and not alias_match and not exact_substring:
            continue

        score = overlap * 1.5 + (1.0 if alias_match else 0.0) + (0.4 if exact_substring else 0.0) + similarity * 0.2
        if score <= 0:
            continue

        candidates.append((score, product))

    candidates.sort(key=lambda item: item[0], reverse=True)
    return [item[1] for item in candidates]


def build_brand_map():
    products = fetch_products()
    brands = {}
    for product in products:
        product_text = normalize_text(product.get('name') or '')
        tokens = product_text.split()
        if not tokens:
            continue
        if tokens[0] in GENERIC_CATEGORIES and len(tokens) > 1:
            brand = tokens[1]
        else:
            brand = tokens[0]
        brands.setdefault(brand, set()).add(product['name'])
    return brands


def find_category_matches(query):
    normalized_query = normalize_text(query)
    if not normalized_query:
        return []

    category_terms = [term for term in preprocess(normalized_query) if term]
    if not category_terms:
        return []

    products = fetch_products()
    category_name_matches = []

    category_hint_terms = set(category_terms)
    category_hint_terms.update(
        term for term in category_terms for term in PRODUCT_TERM_SYNONYMS.get(term, []) if len(term) > 2
    )

    for product in products:
        category_name = normalize_text(product.get('category_name') or '')
        product_name = normalize_text(product.get('name') or '')
        if not category_name and not product_name:
            continue

        category_tokens = set(preprocess(category_name))
        product_tokens = set(preprocess(product_name))

        category_match = bool(category_tokens & category_hint_terms)
        product_match = bool(product_tokens & category_hint_terms)

        if category_match or product_match:
            category_name_matches.append(product)

    return category_name_matches


def extract_brand_name(text):
    normalized = normalize_text(text)
    cleaned = re.sub(r"\b(ada|apakah|ga|gak|nggak|ngga|yang|sama|dengan|tahu|tau|stok|stock|ada berapa|berapa|berapa stok|ada ada)\b", ' ', normalized)
    cleaned = re.sub(r'\s+', ' ', cleaned).strip()
    if not cleaned:
        return None

    brand_map = build_brand_map()
    for brand in brand_map:
        if brand in cleaned:
            return brand

    tokens = cleaned.split()
    for token in tokens:
        for brand in brand_map:
            if SequenceMatcher(None, token, brand).ratio() >= 0.8:
                return brand
    return None


def is_explicit_stock_query(text):
    normalized = normalize_text(text)
    stock_keywords = [
        'stok', 'stock', 'tersedia', 'sedia', 'ready', 'habis',
        'ada stok', 'ada stock', 'stoknya', 'stocknya', 'berapa stok', 'stock nya',
        'stok ada', 'ada stok ga', 'ada stok gak', 'stok gak', 'stok ga'
    ]
    return any(keyword in normalized for keyword in stock_keywords)


def detect_category_hints(text):
    normalized = normalize_text(text)
    if not normalized:
        return []

    tokens = set(preprocess(normalized))
    hints = []
    for category, synonyms in PRODUCT_TERM_SYNONYMS.items():
        if category in tokens:
            hints.append(category)
            continue
        if any(alias in tokens for alias in synonyms if len(alias) > 2):
            hints.append(category)

    if 'air' in tokens or 'minum' in tokens or 'mineral' in tokens or 'minuman' in tokens:
        hints.append('air')
    if 'mie' in tokens or 'indomie' in tokens or 'sedaap' in tokens:
        hints.append('mie')
    if 'rok' in tokens or 'rokok' in tokens:
        hints.append('rokok')
    return hints


def is_food_candidate(product):
    name = normalize_text(product.get('name') or '')
    category_name = normalize_text(product.get('category_name') or '')
    excluded_categories = {'deterjen', 'perlengkapan', 'sabun', 'rokok', 'sembako', 'snack', 'minuman', 'air minum'}
    if category_name in excluded_categories:
        return False
    if category_name == 'makanan':
        return True
    return any(keyword in name for keyword in ['mie', 'indomie', 'makanan'])


def is_beverage_candidate(product):
    name = normalize_text(product.get('name') or '')
    category_name = normalize_text(product.get('category_name') or '')
    excluded_categories = {'deterjen', 'perlengkapan', 'sabun', 'rokok', 'sembako', 'snack', 'makanan'}
    if category_name in excluded_categories:
        return False
    if category_name in {'minuman', 'air minum'}:
        return True
    if any(keyword in name for keyword in ['air', 'minum', 'mineral', 'vit', 'sprite', 'teh', 'kopi', 'cola', 'fanta', 'soda', 'aqua', 'minerale', 'pucuk', 'adem sari']):
        return True
    return False


def build_food_recommendation_response():
    products = [product for product in fetch_products() if is_food_candidate(product)]

    if not products:
        products = [
            {'name': 'Indomie Goreng Ayam Geprek', 'stock': 8},
            {'name': 'Indomie Goreng Special', 'stock': 10},
            {'name': 'Indomie Goreng Rendang', 'stock': 10},
            {'name': 'Mie Sedaap Ayam Bawang', 'stock': 10},
        ]

    lines = [f"- {product['name']} (stok {product.get('stock', 0)})" for product in products[:10]]
    return 'Rekomendasi makanan di Fairuz Mart, terutama mie yang cocok untuk Anda:\n' + '\n'.join(lines)


def build_drink_recommendation_response():
    products = [product for product in fetch_products() if is_beverage_candidate(product)]

    if not products:
        products = [
            {'name': 'Aqua Botol 600ml', 'stock': 10},
            {'name': 'Le Minerale Botol 600ml', 'stock': 8},
            {'name': 'Vit Botol 550ml', 'stock': 6},
            {'name': 'Sprite 390ml', 'stock': 7},
            {'name': 'Teh Pucuk Harum Melati 350ml', 'stock': 10},
        ]

    lines = [f"- {product['name']} (stok {product.get('stock', 0)})" for product in products[:10]]
    return 'Rekomendasi air minum dan minuman di Fairuz Mart:\n' + '\n'.join(lines)


def build_stock_response(user_input):
    queries = split_product_queries(user_input)
    if not queries:
        queries = [normalize_text(user_input)]

    explicit_stock = is_explicit_stock_query(user_input)
    brand_name = extract_brand_name(user_input)
    relevant_matches = []

    for query in queries:
        matches = find_product_matches(query)
        if matches:
            relevant_matches.append((query, matches))

    if relevant_matches:
        responses = []
        for query, matches in relevant_matches:
            if not matches:
                responses.append(f"Maaf, saya belum menemukan produk dengan kata kunci {query}. Silakan sebutkan nama produk atau kategori yang ingin dicek, ya.")
                continue

            line_items = []
            for product in matches:
                stock = int(product.get('stock') or 0)
                status = 'stok' if stock > 0 else 'habis'
                line_items.append(f"- {product['name']} ({status} {stock})")

            if len(line_items) == 1:
                product = matches[0]
                stock = int(product.get('stock') or 0)
                if stock > 0:
                    responses.append(f"Ada {product['name']} di Fairuz Mart dengan stok {stock}.")
                else:
                    responses.append(f"{product['name']} saat ini sedang habis.")
            else:
                if any(keyword in query for keyword in ['rokok', 'rok', 'kretek', 'magnum', 'marlboro', 'djarum', 'sampoerna', 'cigar']):
                    responses.append("Ada beberapa produk Rokok yang sesuai dengan pencarian Anda di Fairuz Mart:\n" + '\n'.join(line_items))
                else:
                    responses.append("Ada beberapa produk yang sesuai dengan pencarian Anda di Fairuz Mart:\n" + '\n'.join(line_items))

        if len(responses) > 1:
            return ' '.join(responses)
        return responses[0] if responses else 'Maaf, saya belum bisa memastikan stok produk yang Anda maksud saat ini. Silakan sebutkan nama produk yang ingin dicek, ya.'

    category_hints = detect_category_hints(user_input)
    if category_hints:
        category_matches = []
        for product in fetch_products():
            product_text = normalize_text(product.get('name') or '')
            product_terms = set(preprocess(product_text))
            if not product_terms:
                continue

            if 'air' in category_hints:
                request_text = normalize_text(user_input)
                is_beverage_request = any(term in request_text.split() for term in ['air', 'minum', 'mineral', 'minuman'])
                if is_beverage_request:
                    beverage_keywords = ['aqua', 'vit', 'minerale', 'mineral', 'air']
                    if any(term in product_text for term in beverage_keywords) or 'minuman' in normalize_text(product.get('category_name') or ''):
                        category_matches.append(product)
                    continue

            if any(hint in product_terms for hint in category_hints):
                category_matches.append(product)
            elif any(hint in product_text for hint in category_hints):
                category_matches.append(product)
        if category_matches:
            lines = []
            for product in category_matches[:12]:
                stock = int(product.get('stock') or 0)
                status = 'stok' if stock > 0 else 'habis'
                lines.append(f"- {product['name']} ({status} {stock})")
            return f"Ada beberapa produk yang sesuai dengan pencarian Anda di Fairuz Mart:\n" + '\n'.join(lines)

    category_matches = find_category_matches(user_input)
    if category_matches:
        category_name = (category_matches[0].get('category_name') or 'produk').strip()
        category_label = category_name.lower()
        if category_name.lower() in {'sabun', 'deterjen', 'rokok', 'minuman', 'makanan', 'snack', 'air minum', 'sembako'}:
            category_label = category_name.lower()
        lines = []
        for product in category_matches:
            stock = int(product.get('stock') or 0)
            if stock > 0:
                lines.append(f"- {product['name']} (stok {stock})")
            else:
                lines.append(f"- {product['name']} (habis)")
        if lines:
            return f"Ada beberapa produk {category_label} yang tersedia di Fairuz Mart:\n" + '\n'.join(lines)

    if not relevant_matches:
        return 'Maaf, saya belum menemukan produk yang sesuai dengan permintaan Anda saat ini. Jika Anda mau, silakan sebutkan nama produk atau kategori yang ingin dicek, ya.'

    if brand_name:
        brand_variants = [product for product in fetch_products() if brand_name in normalize_text(product.get('name') or '')]
        if brand_variants:
            if explicit_stock:
                variant_lines = []
                for variant in brand_variants:
                    stock = int(variant.get('stock') or 0)
                    if stock > 0:
                        variant_lines.append(f"- {variant['name']} (stok {stock})")
                    else:
                        variant_lines.append(f"- {variant['name']} (habis)")
                return f"Ada beberapa varian {brand_name.title()} di Fairuz Mart:\n" + '\n'.join(variant_lines)
            else:
                variant_lines = [variant['name'] for variant in brand_variants]
                return f"Berikut varian {brand_name.title()} yang tersedia:\n- " + '\n- '.join(variant_lines)

    responses = []
    for query, matches in relevant_matches:
        if not matches:
            responses.append(f"Maaf, saya belum menemukan produk dengan kata kunci {query}. Silakan sebutkan nama produk atau kategori yang ingin dicek, ya.")
            continue

        line_items = []
        for product in matches:
            stock = int(product.get('stock') or 0)
            status = 'stok' if stock > 0 else 'habis'
            line_items.append(f"- {product['name']} ({status} {stock})")

        if len(line_items) == 1:
            product = matches[0]
            stock = int(product.get('stock') or 0)
            if stock > 0:
                responses.append(f"Ada {product['name']} di Fairuz Mart dengan stok {stock}.")
            else:
                responses.append(f"{product['name']} saat ini sedang habis.")
        else:
            responses.append("Ada beberapa produk yang sesuai dengan pencarian Anda di Fairuz Mart:\n" + '\n'.join(line_items))

    if len(responses) > 1:
        return ' '.join(responses)
    return responses[0] if responses else 'Maaf, saya belum bisa memastikan stok produk yang Anda maksud saat ini. Silakan sebutkan nama produk yang ingin dicek, ya.'


def looks_like_product_query(text):
    normalized = normalize_text(text)
    queries = split_product_queries(normalized)
    if not queries:
        return False

    known_terms = ['indomie', 'sprite', 'rokok', 'gudang', 'garam', 'teh', 'kopi', 'minuman', 'snack', 'magnum', 'sabun', 'mandi', 'soap', 'body', 'wash', 'bath']
    for query in queries:
        if any(term in query for term in known_terms):
            return True
        if detect_category_hints(query):
            return True
        if find_product_matches(query):
            return True
    return False


def get_response(user_input):
    if not user_input:
        return 'Silakan ketik pertanyaan Anda.'

    normalized_input = normalize_text(user_input)
    cleaned_input = ' '.join(typo_correction_tokens(preprocess(user_input)))

    conversation_reply = detect_conversation_intent(normalized_input)
    if conversation_reply:
        return conversation_reply

    tokens = remove_stopwords(tokenize(normalized_input))
    corrected_tokens = spell_check(stem_tokens(tokens))

    order_reply = detect_order_intent(normalized_input)
    if order_reply:
        return order_reply

    is_stock_query = is_explicit_stock_query(normalized_input) or 'stok' in corrected_tokens or 'sedia' in corrected_tokens or looks_like_product_query(normalized_input)

    if is_stock_query:
        return build_stock_response(normalized_input)

    intent, score = detect_intent(normalized_input)
    if intent and score >= 0.2:
        return random.choice(intent.get('responses', []))

    return 'Saya bisa membantu cek stok produk, jam operasional, metode pembayaran, dan rekomendasi barang. Kalau Anda mau, sebutkan saja nama produk atau kebutuhan Anda.'


from flask import Flask, request, jsonify

app = Flask(__name__)

@app.route('/', methods=['GET'])
def index():
    return jsonify({
        'status': 'ok',
        'message': 'FairuzBot API is running. POST /chat with parameter message.'
    })

@app.route('/chat', methods=['POST'])
def chat():
    if request.is_json:
        payload = request.get_json(silent=True) or {}
        message = payload.get('message', '')
    else:
        message = request.form.get('message', '')
    message = str(message).strip()
    if not message:
        return jsonify({
            'status': 'error',
            'response': 'Pesan tidak ditemukan'
        }), 400

    response_text = get_response(message)
    return jsonify({
        'status': 'success',
        'response': response_text
    })

if __name__ == '__main__':
    if len(sys.argv) > 1:
        print(get_response(sys.argv[1]))
    else:
        app.run(host='0.0.0.0', port=int(os.getenv('PORT', 8080)), debug=False)
