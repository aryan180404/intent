"""
Intent Recognition Assistant (CLINC150) - deployable chat app.
Aryan Agarwal, College of Engineering Pune.

On start-up the app downloads CLINC150 from the dataset authors' repository, trains the best model
from the project (word and character features with logistic regression), tunes the out-of-scope
threshold on the validation set and serves a chat interface. Full analysis and the comparison of
18 models: https://github.com/aryan180404/intent
"""
import json, re, time, urllib.request
from pathlib import Path

import numpy as np
import gradio as gr
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

OOS = "oos"
BASE_URL = "https://raw.githubusercontent.com/clinc/oos-eval/master/data/"
DATA_DIR = Path("data"); DATA_DIR.mkdir(exist_ok=True)

def load_json(name):
    path = DATA_DIR / name
    if not path.exists():
        urllib.request.urlretrieve(BASE_URL + name, path)
    return json.loads(path.read_text(encoding="utf-8"))

def clean(text):
    return re.sub(r"\s+", " ", str(text).lower().strip())

# ---------------- data ----------------
raw = load_json("data_full.json")
domains = load_json("domains.json")
intent_to_domain = {i: d for d, intents in domains.items() for i in intents}

def split(*keys):
    pairs = [(clean(t), l) for k in keys for t, l in raw[k] if t and l and clean(t)]
    return [p[0] for p in pairs], np.array([p[1] for p in pairs])

X_train, y_train = split("train", "oos_train")
X_val, y_val = split("val", "oos_val")
train_set = set(X_train)
keep = [i for i, t in enumerate(X_val) if t not in train_set]          # no leakage into validation
X_val, y_val = [X_val[i] for i in keep], y_val[keep]

# ---------------- model ----------------
start = time.time()
model = Pipeline([
    ("features", FeatureUnion([
        ("words", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
        ("characters", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)),
    ])),
    ("model", LogisticRegression(C=10, max_iter=2000)),
]).fit(X_train, y_train)
LABELS = model.classes_

def apply_threshold(proba, t):
    pred = LABELS[proba.argmax(1)].astype(object)
    pred[proba.max(1) < t] = OOS
    return pred

proba_val = model.predict_proba(X_val)
in_scope = y_val != OOS
best_t, best = 0.0, -1.0
for t in np.round(np.arange(0, 1, 0.01), 2):
    p = apply_threshold(proba_val, t)
    score = 0.5 * (np.mean(p[in_scope] == y_val[in_scope]) + np.mean(p[~in_scope] == OOS))
    if score > best:
        best_t, best = float(t), float(score)
THRESHOLD = best_t
print(f"Model ready in {time.time() - start:.0f} s, threshold {THRESHOLD:.2f}, validation balanced score {best:.3f}")

readable = lambda label: label.replace("_", " ")

def understand(message, threshold):
    proba = model.predict_proba([clean(message)])[0]
    top = np.argsort(proba)[::-1][:5]
    intent = LABELS[top[0]] if proba[top[0]] >= threshold else OOS
    return intent, float(proba[top[0]]), {readable(LABELS[i]): float(proba[i]) for i in top}

SMALL_TALK = {
    "greeting": "Hello! How can I help you today?",
    "goodbye": "Goodbye, have a great day!",
    "thank_you": "You're welcome!",
    "are_you_a_bot": "Yes, I'm a virtual assistant built on an intent recognition model.",
    "what_is_your_name": "I'm the intent recognition assistant built by Aryan Agarwal.",
    "who_made_you": "I was built by Aryan Agarwal as a data science project.",
    "how_old_are_you": "I was trained a few seconds after this page started!",
    "tell_joke": "Why did the model break up with the dataset? It found it had too many issues.",
    "meaning_of_life": "Probably 42, but my training data was inconclusive.",
    "fun_fact": "Fun fact: I know 150 intents across 10 domains.",
    "what_are_your_hobbies": "Classifying sentences, mostly.",
    "do_you_have_pets": "No pets, just parameters.",
    "where_are_you_from": "I live on Hugging Face Spaces.",
    "what_can_i_ask_you": "Ask me about banking, credit cards, travel, work, home, kitchen and dining, cars and commuting, utilities, or just chat.",
    "who_do_you_work_for": "I work for whoever is chatting with me right now.",
}
DOMAIN_SERVICE = {
    "banking": "the banking service", "credit_cards": "the credit card service", "kitchen_and_dining": "the kitchen and dining service",
    "home": "the smart home service", "auto_and_commute": "the auto and commute service", "travel": "the travel service",
    "utility": "the utility tools", "work": "the workplace service", "small_talk": "small talk", "meta": "the assistant settings",
}

# ---------- Action layer: turns a recognised intent into a useful answer ----------
# A real assistant connects each intent to a service (the bank's system, a calendar, a flight search).
# Here a demo bank account and some working tools stand in for those services.
import datetime, random as _random

DEMO = {
    "name": None,
    "accounts": {"savings": 125000.00, "checking": 48250.00},
    "frozen": False,
    "transactions": [("2026-11-25", "Swiggy order", -486.00), ("2026-11-24", "Salary credit", 65000.00),
                     ("2026-11-23", "Electricity bill", -2340.00), ("2026-11-22", "Amazon purchase", -1899.00),
                     ("2026-11-20", "Metro card recharge", -500.00)],
    "bills": {"electricity": (2340.00, "5 December"), "mobile": (599.00, "8 December"), "credit card": (18450.00, "12 December")},
    "credit_limit": 200000, "credit_score": 762, "rewards": 4820,
    "shopping_list": ["milk", "bread"], "todo_list": ["submit project report"], "reminders": [], "calendar": [],
    "alarms": [], "timers": [],
}
EXCHANGE_RATES = {"usd": 84.50, "dollar": 84.50, "eur": 89.20, "euro": 89.20, "gbp": 106.80, "pound": 106.80,
                  "aed": 23.00, "dirham": 23.00, "jpy": 0.56, "yen": 0.56, "sgd": 63.10}
CALORIES = {"banana": 105, "apple": 95, "egg": 78, "roti": 120, "chapati": 120, "rice": 205, "samosa": 260,
            "dosa": 170, "idli": 58, "paneer": 265, "pizza": 285, "burger": 354, "milk": 103, "orange": 62, "mango": 200}
RECIPES = {"paneer butter masala": "Sauté onion, ginger and garlic in butter, add tomato purée and spices, simmer, stir in cream and paneer cubes, finish with kasuri methi.",
           "pasta": "Boil pasta, sauté garlic in olive oil, add tomato sauce and herbs, toss with the pasta and top with cheese.",
           "omelette": "Whisk 2 eggs with salt and pepper, add chopped onion and chilli, cook in a buttered pan for 2 minutes each side.",
           "dal": "Pressure-cook toor dal with turmeric, then add a tadka of ghee, cumin, garlic, chilli and tomato."}
TIMEZONES = {"london": 0, "new york": -5, "dubai": 4, "tokyo": 9, "singapore": 8, "sydney": 11, "paris": 1, "san francisco": -8, "india": 5.5}
CONVERSIONS = {("km", "miles"): 0.621371, ("kilometers", "miles"): 0.621371, ("miles", "km"): 1.60934, ("miles", "kilometers"): 1.60934,
               ("kg", "pounds"): 2.20462, ("kilograms", "pounds"): 2.20462, ("pounds", "kg"): 0.453592, ("pounds", "kilograms"): 0.453592,
               ("meters", "feet"): 3.28084, ("feet", "meters"): 0.3048, ("inches", "cm"): 2.54, ("cm", "inches"): 0.393701,
               ("liters", "gallons"): 0.264172, ("gallons", "liters"): 3.78541}

def _now():
    return datetime.datetime.utcnow() + datetime.timedelta(hours=5, minutes=30)   # India Standard Time

def _rupees(x):
    s = f"{abs(x):,.2f}"
    whole, frac = s.split(".")
    digits = whole.replace(",", "")
    if len(digits) > 3:                                    # Indian grouping: 1,25,000
        head, tail = digits[:-3], digits[-3:]
        head = ",".join([head[max(0, i - 2):i] for i in range(len(head), 0, -2)][::-1])
        whole = head + "," + tail
    return ("-" if x < 0 else "") + "₹" + whole + "." + frac

def _amount(msg):
    m = re.search(r"(\d[\d,]*(?:\.\d+)?)\s*(k\b|thousand|lakh)?", msg)
    if not m:
        return None
    value = float(m.group(1).replace(",", ""))
    unit = (m.group(2) or "").lower()
    return value * (1000 if unit in ("k", "thousand") else 100000 if unit == "lakh" else 1)

def _account(msg, default=None):
    if "saving" in msg: return "savings"
    if "check" in msg or "current" in msg: return "checking"
    return default

def _after(msg, words):
    m = re.search(r"\b(?:" + "|".join(words) + r")\s+(?:my\s+|the\s+)?([a-z][a-z\s]{1,30}?)(?:\s+(?:on|for|at|next|tomorrow|today|this|from|in|please)\b|$)", msg)
    return m.group(1).strip() if m else None

def _list_item(msg, list_words):
    m = re.search(r"\badd\s+(.+?)\s+(?:to|on|in)\s+(?:my\s+|the\s+)?(?:" + list_words + r")", msg)
    if m: return m.group(1).strip()
    m = re.search(r"\b(?:remove|delete|take)\s+(.+?)\s+(?:from|off)\s+", msg)
    return m.group(1).strip() if m else None

def _duration(msg):
    m = re.search(r"(\d+|one|two|three|five|ten|fifteen|twenty|thirty)\s*(second|sec|minute|min|hour|hr)s?", msg)
    if not m: return None
    words = {"one": 1, "two": 2, "three": 3, "five": 5, "ten": 10, "fifteen": 15, "twenty": 20, "thirty": 30}
    n = int(words.get(m.group(1), m.group(1) if m.group(1).isdigit() else 0))
    unit = {"sec": "second", "min": "minute", "hr": "hour"}.get(m.group(2), m.group(2))
    return n, unit

def _clock(msg):
    m = re.search(r"(\d{1,2})(?::(\d{2}))?\s*(am|pm|a\.m\.|p\.m\.)?", msg)
    if not m: return None
    return f"{m.group(1)}:{m.group(2) or '00'} {(m.group(3) or '').replace('.', '').upper()}".strip()

def _calculate(msg):
    expr = msg.lower()
    for word, symbol in [("plus", "+"), ("minus", "-"), ("times", "*"), ("multiplied by", "*"), ("divided by", "/"),
                         ("into", "*"), ("x", "*"), ("over", "/")]:
        expr = re.sub(r"\b" + word + r"\b", symbol, expr)
    m = re.search(r"\d+(?:\.\d+)?(?:\s*[-+*/]\s*\d+(?:\.\d+)?)+", expr)
    if m:
        try:
            result = eval(m.group(0), {"__builtins__": {}}, {})       # only digits and + - * / reach here
            return f"{m.group(0)} = {round(result, 4):,}"
        except ZeroDivisionError:
            return "You can't divide by zero."
    p = re.search(r"(\d+(?:\.\d+)?)\s*(?:%|percent)\s*of\s*(\d+(?:\.\d+)?)", expr)
    if p:
        return f"{p.group(1)}% of {p.group(2)} = {float(p.group(1)) * float(p.group(2)) / 100:,.2f}"
    return None

def _convert(msg):
    m = re.search(r"(\d+(?:\.\d+)?)\s*([a-z]+)\s+(?:to|in|into)\s+([a-z]+)", msg)
    if m:
        value, a, b = float(m.group(1)), m.group(2), m.group(3)
        if (a, b) in CONVERSIONS:
            return f"{value:g} {a} = {value * CONVERSIONS[(a, b)]:,.2f} {b}"
        if a.startswith("c") and b.startswith("f"):
            return f"{value:g}°C = {value * 9 / 5 + 32:.1f}°F"
        if a.startswith("f") and b.startswith("c"):
            return f"{value:g}°F = {(value - 32) * 5 / 9:.1f}°C"
    return None

def act(intent, message):
    msg = message.lower()
    d = DEMO
    # ---------------- banking ----------------
    if intent == "balance":
        acc = _account(msg)
        if acc:
            return f"Your **{acc}** balance is **{_rupees(d['accounts'][acc])}**."
        return (f"Savings: **{_rupees(d['accounts']['savings'])}**  \nChecking: **{_rupees(d['accounts']['checking'])}**  \n"
                f"Total: **{_rupees(sum(d['accounts'].values()))}**")
    if intent == "transfer":
        if d["frozen"]:
            return "Your account is frozen, so transfers are blocked. Say 'unfreeze my account' to continue."
        amount = _amount(msg)
        if not amount:
            return "How much would you like to transfer, and to which account?"
        to = "savings" if re.search(r"to (?:my )?saving", msg) else "checking" if re.search(r"to (?:my )?(?:checking|current)", msg) else None
        source = "checking" if to == "savings" else "savings"
        if to is None:
            payee = _after(msg, ["to"]) or "the recipient"
            d["accounts"]["savings"] -= amount
            d["transactions"].insert(0, (str(_now().date()), f"Transfer to {payee}", -amount))
            return f"Sent **{_rupees(amount)}** to **{payee}** from your savings. New savings balance: **{_rupees(d['accounts']['savings'])}**."
        if d["accounts"][source] < amount:
            return f"Not enough money in {source}: you have {_rupees(d['accounts'][source])}."
        d["accounts"][source] -= amount; d["accounts"][to] += amount
        d["transactions"].insert(0, (str(_now().date()), f"Transfer {source} → {to}", -amount))
        return (f"Moved **{_rupees(amount)}** from {source} to {to}.  \n"
                f"Savings: {_rupees(d['accounts']['savings'])} · Checking: {_rupees(d['accounts']['checking'])}")
    if intent == "transactions":
        rows = "  \n".join(f"{day} · {what} · {_rupees(amt)}" for day, what, amt in d["transactions"][:5])
        return "Your latest transactions:  \n" + rows
    if intent == "spending_history":
        spent = -sum(a for _, _, a in d["transactions"] if a < 0)
        return f"You've spent **{_rupees(spent)}** recently. The largest item was the electricity bill ({_rupees(2340)})."
    if intent == "freeze_account":
        if "unfreeze" in msg:
            d["frozen"] = False; return "Your account is active again."
        d["frozen"] = True
        return "Done, your account is **frozen**. No payments or transfers will go through until you unfreeze it."
    if intent == "account_blocked":
        return "Your account is blocked." if d["frozen"] else "Your account isn't blocked. Everything looks normal."
    if intent in ("bill_balance", "bill_due", "min_payment"):
        name = next((b for b in d["bills"] if b.split()[0] in msg), None)
        bills = {name: d["bills"][name]} if name else d["bills"]
        lines = "  \n".join(f"{b.title()}: {_rupees(amt)}, due {due}" for b, (amt, due) in bills.items())
        if intent == "min_payment":
            return f"The minimum payment on your credit card is **{_rupees(d['bills']['credit card'][0] * 0.05)}** (5% of {_rupees(d['bills']['credit card'][0])})."
        return lines
    if intent == "pay_bill":
        name = next((b for b in d["bills"] if b.split()[0] in msg), None)
        if not name:
            return "Which bill would you like to pay: " + ", ".join(d["bills"]) + "?"
        amt, _ = d["bills"].pop(name)
        d["accounts"]["savings"] -= amt
        d["transactions"].insert(0, (str(_now().date()), f"{name.title()} bill", -amt))
        return f"Paid your **{name}** bill of **{_rupees(amt)}**. New savings balance: {_rupees(d['accounts']['savings'])}."
    if intent == "interest_rate":
        return "Your savings account earns **3.5% a year**, paid quarterly."
    if intent == "routing":
        return "Your branch code (IFSC) is **DEMO0001234** and your account number ends in **4417**."
    if intent == "pin_change":
        return "For security, I've sent a one-time link to your registered mobile number to set a new PIN."
    if intent == "order_checks":
        return "A new cheque book with 25 leaves will reach your registered address in 5 to 7 working days."
    if intent == "report_fraud":
        d["frozen"] = True
        return "I've **frozen your account** to stop further transactions and raised a fraud case. Our team will call you within 2 hours."
    # ---------------- credit cards ----------------
    if intent == "credit_limit":
        return f"Your credit limit is **{_rupees(d['credit_limit'])}**, with {_rupees(d['credit_limit'] - d['bills'].get('credit card', (0,))[0])} available."
    if intent == "credit_limit_change":
        return "You're eligible for an increase to ₹2,50,000. I've submitted the request; you'll hear back within 48 hours."
    if intent == "credit_score":
        return f"Your credit score is **{d['credit_score']}**, which is rated *very good*."
    if intent == "improve_credit_score":
        return "To improve your score: pay every bill on time, keep card usage under 30% of the limit, avoid many new loan applications, and keep old accounts open."
    if intent == "rewards_balance":
        return f"You have **{d['rewards']:,} reward points**, worth about {_rupees(d['rewards'] * 0.25)}."
    if intent == "redeem_rewards":
        value = d["rewards"] * 0.25; d["rewards"] = 0
        return f"Redeemed your points for a **{_rupees(value)}** statement credit."
    if intent == "card_declined":
        return "Your card was declined because the transaction was flagged as unusual. I've cleared the flag, so please try again."
    if intent in ("report_lost_card", "damaged_card", "new_card"):
        return "I've blocked your old card and ordered a replacement. It will arrive in 5 to 7 working days."
    if intent == "replacement_card_duration":
        return "Replacement cards usually arrive in 5 to 7 working days."
    if intent == "expiration_date":
        return "Your card expires in **08/2029**."
    if intent == "apr":
        return "Your card's interest rate is 3.5% a month (42% a year) on unpaid balances."
    if intent == "international_fees":
        return "International transactions carry a 3.5% foreign currency markup."
    if intent == "application_status":
        return "Your card application is **approved**. The card will be dispatched within 3 working days."
    # ---------------- utility ----------------
    if intent == "time":
        place = next((p for p in TIMEZONES if p in msg), None)
        if place and place != "india":
            t = _now() + datetime.timedelta(hours=TIMEZONES[place] - 5.5)
            return f"It's **{t.strftime('%I:%M %p')}** in {place.title()}."
        return f"It's **{_now().strftime('%I:%M %p')}** (India Standard Time)."
    if intent == "date":
        return f"Today is **{_now().strftime('%A, %d %B %Y')}**."
    if intent == "timer":
        dur = _duration(msg)
        if not dur: return "How long should the timer run?"
        d["timers"].append(dur)
        return f"Timer set for **{dur[0]} {dur[1]}{'s' if dur[0] != 1 else ''}**."
    if intent == "alarm":
        clock = _clock(msg)
        if not clock:
            return ("Your alarms: " + ", ".join(d["alarms"])) if d["alarms"] else "What time should I set the alarm for?"
        d["alarms"].append(clock)
        return f"Alarm set for **{clock}**."
    if intent == "calculator":
        return _calculate(msg) or "Tell me the calculation, for example 'what is 245 times 12'."
    if intent == "measurement_conversion":
        return _convert(msg) or "Tell me what to convert, for example '5 km to miles' or '30 celsius to fahrenheit'."
    if intent == "flip_coin":
        return f"It's **{_random.choice(['heads', 'tails'])}**!"
    if intent == "roll_dice":
        return f"You rolled a **{_random.randint(1, 6)}**."
    if intent == "spelling":
        word = re.sub(r".*\b(?:spell|spelling of|spelled)\s+", "", msg).strip(" ?")
        return f"**{word}** is spelled: " + "-".join(word.upper()) if word else "Which word should I spell?"
    if intent == "weather":
        return "It's 27°C and sunny in Pune, with a light breeze. (Demo data: a real assistant would call a weather service here.)"
    if intent in ("find_phone", "share_location", "make_call", "text"):
        return {"find_phone": "Your phone is ringing at full volume now.", "share_location": "Your live location is shared for 1 hour.",
                "make_call": f"Calling {_after(msg, ['call', 'dial', 'ring']) or 'that contact'} now.",
                "text": "Message sent."}[intent]
    if intent == "definition":
        word = re.sub(r".*\b(?:mean|meaning of|define|definition of)\s+", "", msg).strip(" ?")
        return f"I'd look up **{word}** in a dictionary service here."
    # ---------------- travel ----------------
    if intent == "exchange_rate":
        cur = next((c for c in EXCHANGE_RATES if c in msg), "usd")
        amount = _amount(msg) or 1
        code = {"dollar": "USD", "euro": "EUR", "pound": "GBP", "dirham": "AED", "yen": "JPY"}.get(cur, cur.upper())
        return f"{amount:g} {code} = **{_rupees(amount * EXCHANGE_RATES[cur])}** (demo rate)."
    if intent == "timezone":
        place = next((p for p in TIMEZONES if p in msg and p != "india"), None)
        if not place: return "Which city's time zone would you like?"
        diff = TIMEZONES[place] - 5.5
        return f"{place.title()} is {abs(diff):g} hours {'ahead of' if diff > 0 else 'behind'} India."
    if intent == "book_flight":
        dest = _after(msg, ["to"]) or "your destination"
        return f"I found 3 flights to **{dest.title()}**. The cheapest is ₹4,850 at 7:15 AM. Shall I book it?"
    if intent == "book_hotel":
        city = _after(msg, ["in", "at"]) or "that city"
        return f"Top pick in **{city.title()}**: a 4-star hotel at ₹3,900 a night with free breakfast. Shall I book it?"
    if intent == "flight_status":
        return "Your flight is **on time**, departing 6:40 PM from gate 22."
    if intent == "travel_suggestion":
        return "Popular right now: Goa for beaches, Manali for snow, Jaipur for history, and Coorg for a quiet weekend."
    if intent == "plug_type":
        return "Most of Europe uses type C and F plugs, the UK uses type G, and the United States uses type A and B. India uses types C, D and M."
    if intent == "carry_on":
        return "Most Indian airlines allow one 7 kg cabin bag plus a small personal item."
    if intent == "car_rental":
        return "A compact car is available from ₹1,800 a day. Shall I reserve one?"
    # ---------------- kitchen and dining ----------------
    if intent in ("calories", "nutrition_info"):
        food = next((f for f in CALORIES if f in msg), None)
        return f"One serving of **{food}** has about **{CALORIES[food]} calories**." if food else "Which food would you like to know about?"
    if intent == "recipe":
        dish = next((r for r in RECIPES if r in msg or r.split()[0] in msg), None)
        return f"**{dish.title()}:** {RECIPES[dish]}" if dish else "I can help with paneer butter masala, pasta, omelette or dal. Which one?"
    if intent == "meal_suggestion":
        return "How about rajma chawal for lunch, or a quick vegetable pulao if you're short on time?"
    if intent == "restaurant_reservation":
        return "Table for 2 booked at 8 PM tonight. You'll get a confirmation message shortly."
    if intent == "restaurant_suggestion":
        return "Highly rated nearby: Vaishali for South Indian, Malaka Spice for Asian, and Shabree for a Maharashtrian thali."
    # ---------------- home ----------------
    for list_name, add_intent, show_intent, words in [("shopping_list", "shopping_list_update", "shopping_list", "shopping|grocery"),
                                                      ("todo_list", "todo_list_update", "todo_list", "to-do|todo|to do|task")]:
        if intent in (add_intent, show_intent):
            item = _list_item(msg, words)
            if intent == add_intent and item:
                if re.search(r"\b(remove|delete|take)\b", msg):
                    if item in d[list_name]: d[list_name].remove(item)
                    return f"Removed **{item}**. Your list: " + (", ".join(d[list_name]) or "empty")
                d[list_name].append(item)
                return f"Added **{item}**. Your list: " + ", ".join(d[list_name])
            return "Your list: " + (", ".join(d[list_name]) or "empty")
    if intent in ("reminder", "reminder_update"):
        what = re.sub(r".*\bremind me (?:to )?", "", msg) if "remind me" in msg else None
        if intent == "reminder_update" and what:
            d["reminders"].append(what); return f"I'll remind you to **{what}**."
        return ("Your reminders: " + "; ".join(d["reminders"])) if d["reminders"] else "You have no reminders yet."
    if intent in ("calendar", "calendar_update"):
        if intent == "calendar_update":
            d["calendar"].append(message); return "Added to your calendar."
        return ("On your calendar: " + "; ".join(d["calendar"])) if d["calendar"] else "Your calendar is clear today."
    # ---------------- work ----------------
    if intent == "payday":
        return "Your next salary credit is on **1 December**."
    if intent in ("pto_balance", "pto_used"):
        return "You have **12 days** of paid leave left this year and have used 9."
    if intent == "next_holiday":
        return "The next holiday is **Christmas, 25 December**."
    if intent == "meeting_schedule":
        return "Today: team stand-up at 10:00 AM and project review at 3:30 PM."
    # ---------------- small talk and meta ----------------
    if intent == "change_user_name" or (intent == "user_name" and "call me" in msg):
        m = re.search(r"(?:call me|my name is|name to)\s+([a-z]+)", msg)
        if m:
            d["name"] = m.group(1).title(); return f"Nice to meet you, **{d['name']}**!"
    if intent == "user_name":
        return f"Your name is **{d['name']}**." if d["name"] else "You haven't told me your name. Say 'call me' and your name."
    if intent == "greeting" and d["name"]:
        return f"Hello {d['name']}! How can I help you today?"
    return None    # no action for this intent: fall back to the template reply


META_REPLIES = {
    "yes": "Great, confirmed!", "no": "Okay, I won't do that.", "maybe": "No problem, take your time and let me know.",
    "cancel": "Okay, I've cancelled that.", "repeat": "Sure, here it is again.",
    "change_ai_name": "Sure, you can give me a new name.", "change_language": "Okay, switching the language.",
    "change_accent": "Okay, changing my accent.", "change_volume": "Adjusting the volume.",
    "change_speed": "Adjusting how fast I speak.", "whisper_mode": "Whisper mode is on.",
    "reset_settings": "All settings are back to their defaults.", "sync_device": "Syncing your device now.",
}

SMALL_TALK.update(META_REPLIES)

def reply(intent, message):
    if intent == OOS:
        return ("Sorry, that's outside what I can help with. I handle banking, credit cards, travel, work, "
                "home, kitchen and dining, cars and commuting, utilities and small talk.")
    try:
        answer = act(intent, message)
        if answer:
            return answer
    except Exception as error:
        print("Action failed:", error)
    if intent in SMALL_TALK:
        return SMALL_TALK[intent]
    domain = intent_to_domain.get(intent, "unknown")
    return f"Got it, you'd like help with **{readable(intent)}**. I would now pass this to {DOMAIN_SERVICE.get(domain, 'the right service')}."

def details(intent, confidence, threshold):
    status = "out of scope (declined)" if intent == OOS else "in scope"
    return (f"**Predicted intent:** `{intent}`  \n**Domain:** {intent_to_domain.get(intent, 'out_of_scope')}  \n"
            f"**Confidence:** {confidence:.1%}  \n**Status:** {status}  \n**Threshold:** {threshold:.2f}")

def respond(message, history, threshold):
    history = history or []
    if not message or not message.strip():
        return history, "", gr.update(), gr.update()
    intent, confidence, top5 = understand(message, threshold)
    history = history + [{"role": "user", "content": message}, {"role": "assistant", "content": reply(intent, message)}]
    return history, "", top5, details(intent, confidence, threshold)

EXAMPLES = ["what's my account balance", "transfer 5000 to my savings account", "show my recent transactions",
            "set a timer for ten minutes", "what is 245 times 12", "add eggs to my shopping list",
            "how many calories in a banana", "book me a flight to delhi", "who won the cricket world cup"]

with gr.Blocks(title="Intent Recognition Assistant") as demo:
    gr.Markdown(
        "## Intent Recognition Assistant\n"
        "Understands **150 intents** across 10 domains and politely declines anything out of scope. "
        "The right panel shows how the model understood you. Bank data is a demo account.  \n"
        "Built by **Aryan Agarwal** · [Full project and analysis on GitHub](https://github.com/aryan180404/intent)")
    with gr.Row():
        with gr.Column(scale=3):
            chatbot = gr.Chatbot(height=460, label="Conversation")
            box = gr.Textbox(placeholder="Type a message, for example: transfer 500 rupees to my savings account", label="Your message")
            with gr.Row():
                send = gr.Button("Send", variant="primary")
                clear = gr.Button("Clear")
            gr.Examples(EXAMPLES, inputs=box)
        with gr.Column(scale=2):
            threshold = gr.Slider(0, 1, value=THRESHOLD, step=0.01, label="Out-of-scope threshold",
                                  info="Higher rejects more off-topic messages, but also some valid ones")
            top5 = gr.Label(num_top_classes=5, label="Top 5 intents")
            info = gr.Markdown()
    send.click(respond, [box, chatbot, threshold], [chatbot, box, top5, info], api_name="respond")
    box.submit(respond, [box, chatbot, threshold], [chatbot, box, top5, info])
    clear.click(lambda: ([], "", None, ""), None, [chatbot, box, top5, info])

if __name__ == "__main__":
    demo.launch()
