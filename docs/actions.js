// Action layer: turns a recognised intent into a useful answer.
// A real assistant would call the bank's system, a calendar or a flight search here.
// This demo uses a pretend bank account and working tools, and remembers changes during the visit.
(function (root) {
  "use strict";

  function freshState() {
    return {
      name: null,
      accounts: { savings: 125000, checking: 48250 },
      frozen: false,
      transactions: [["2026-11-25", "Swiggy order", -486], ["2026-11-24", "Salary credit", 65000],
                     ["2026-11-23", "Electricity bill", -2340], ["2026-11-22", "Amazon purchase", -1899],
                     ["2026-11-20", "Metro card recharge", -500]],
      bills: { electricity: [2340, "5 December"], mobile: [599, "8 December"], "credit card": [18450, "12 December"] },
      creditLimit: 200000, creditScore: 762, rewards: 4820,
      shopping: ["milk", "bread"], todo: ["submit project report"], reminders: [], calendar: [], alarms: [], timers: [],
    };
  }
  let S = freshState();

  const RATES = { usd: 84.5, dollar: 84.5, eur: 89.2, euro: 89.2, gbp: 106.8, pound: 106.8, aed: 23, dirham: 23, jpy: 0.56, yen: 0.56, sgd: 63.1 };
  const CODES = { dollar: "USD", euro: "EUR", pound: "GBP", dirham: "AED", yen: "JPY" };
  const CALORIES = { banana: 105, apple: 95, egg: 78, roti: 120, chapati: 120, rice: 205, samosa: 260, dosa: 170, idli: 58,
                     paneer: 265, pizza: 285, burger: 354, milk: 103, orange: 62, mango: 200 };
  const RECIPES = {
    "paneer butter masala": "Sauté onion, ginger and garlic in butter, add tomato purée and spices, simmer, stir in cream and paneer cubes, finish with kasuri methi.",
    pasta: "Boil pasta, sauté garlic in olive oil, add tomato sauce and herbs, toss with the pasta and top with cheese.",
    omelette: "Whisk 2 eggs with salt and pepper, add chopped onion and chilli, cook in a buttered pan for 2 minutes each side.",
    dal: "Pressure-cook toor dal with turmeric, then add a tadka of ghee, cumin, garlic, chilli and tomato.",
  };
  const ZONES = { london: 0, "new york": -5, dubai: 4, tokyo: 9, singapore: 8, sydney: 11, paris: 1, "san francisco": -8 };
  const CONVERSIONS = { "km>miles": 0.621371, "kilometers>miles": 0.621371, "miles>km": 1.60934, "miles>kilometers": 1.60934,
    "kg>pounds": 2.20462, "kilograms>pounds": 2.20462, "pounds>kg": 0.453592, "pounds>kilograms": 0.453592,
    "meters>feet": 3.28084, "feet>meters": 0.3048, "inches>cm": 2.54, "cm>inches": 0.393701, "liters>gallons": 0.264172, "gallons>liters": 3.78541 };
  const SMALL_TALK = {
    greeting: "Hello! How can I help you today?", goodbye: "Goodbye, have a great day!", thank_you: "You're welcome!",
    are_you_a_bot: "Yes, I'm a virtual assistant built on an intent recognition model.",
    what_is_your_name: "I'm the intent recognition assistant built by Aryan Agarwal.",
    who_made_you: "I was built by Aryan Agarwal as a data science project.",
    how_old_are_you: "I was trained on 15,100 sentences, so in sentences I'm quite experienced!",
    tell_joke: "Why did the model break up with the dataset? It found it had too many issues.",
    meaning_of_life: "Probably 42, but my training data was inconclusive.",
    fun_fact: "Fun fact: I know 150 intents across 10 domains, and I run entirely inside your browser.",
    what_are_your_hobbies: "Classifying sentences, mostly.", do_you_have_pets: "No pets, just parameters.",
    where_are_you_from: "I live inside this web page. Nothing you type leaves your browser.",
    what_can_i_ask_you: "Ask me about banking, credit cards, travel, work, home, kitchen and dining, cars and commuting, utilities, or just chat.",
    who_do_you_work_for: "I work for whoever is chatting with me right now.",
    yes: "Great, confirmed!", no: "Okay, I won't do that.", maybe: "No problem, take your time and let me know.",
    cancel: "Okay, I've cancelled that.", repeat: "Sure, here it is again.", change_ai_name: "Sure, you can give me a new name.",
    change_language: "Okay, switching the language.", change_accent: "Okay, changing my accent.", change_volume: "Adjusting the volume.",
    change_speed: "Adjusting how fast I speak.", whisper_mode: "Whisper mode is on.",
    reset_settings: "All settings are back to their defaults.", sync_device: "Syncing your device now.",
  };
  const SERVICE = { banking: "the banking service", credit_cards: "the credit card service", kitchen_and_dining: "the kitchen and dining service",
    home: "the smart home service", auto_and_commute: "the auto and commute service", travel: "the travel service",
    utility: "the utility tools", work: "the workplace service", small_talk: "small talk", meta: "the assistant settings" };

  const rupees = x => (x < 0 ? "-" : "") + "₹" + Math.abs(x).toLocaleString("en-IN", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  const today = () => new Date().toLocaleDateString("en-CA", { timeZone: "Asia/Kolkata" });
  const title = s => s.replace(/\b\w/g, c => c.toUpperCase());
  const readable = s => s.replace(/_/g, " ");
  const pick = list => list[Math.floor(Math.random() * list.length)];

  function amount(msg) {
    const m = msg.match(/(\d[\d,]*(?:\.\d+)?)\s*(k\b|thousand|lakh)?/);
    if (!m) return null;
    const v = parseFloat(m[1].replace(/,/g, ""));
    return v * (m[2] === "k" || m[2] === "thousand" ? 1000 : m[2] === "lakh" ? 100000 : 1);
  }
  const account = msg => /saving/.test(msg) ? "savings" : /check|current/.test(msg) ? "checking" : null;
  function after(msg, words) {
    const re = new RegExp("\\b(?:" + words.join("|") + ")\\s+(?:my\\s+|the\\s+)?([a-z][a-z\\s]{1,30}?)(?:\\s+(?:on|for|at|next|tomorrow|today|this|from|in|please)\\b|$)");
    const m = msg.match(re);
    return m ? m[1].trim() : null;
  }
  function listItem(msg, words) {
    let m = msg.match(new RegExp("\\badd\\s+(.+?)\\s+(?:to|on|in)\\s+(?:my\\s+|the\\s+)?(?:" + words + ")"));
    if (m) return m[1].trim();
    m = msg.match(/\b(?:remove|delete|take)\s+(.+?)\s+(?:from|off)\s+/);
    return m ? m[1].trim() : null;
  }
  function duration(msg) {
    const m = msg.match(/(\d+|one|two|three|five|ten|fifteen|twenty|thirty)\s*(second|sec|minute|min|hour|hr)s?/);
    if (!m) return null;
    const words = { one: 1, two: 2, three: 3, five: 5, ten: 10, fifteen: 15, twenty: 20, thirty: 30 };
    const n = words[m[1]] || parseInt(m[1], 10);
    const unit = { sec: "second", min: "minute", hr: "hour" }[m[2]] || m[2];
    return [n, unit];
  }
  function clock(msg) {
    const m = msg.match(/(\d{1,2})(?::(\d{2}))?\s*(am|pm|a\.m\.|p\.m\.)?/);
    return m ? `${m[1]}:${m[2] || "00"} ${(m[3] || "").replace(/\./g, "").toUpperCase()}`.trim() : null;
  }
  function calculate(msg) {
    let e = msg;
    for (const [w, s] of [["plus", "+"], ["minus", "-"], ["times", "*"], ["multiplied by", "*"], ["divided by", "/"], ["into", "*"], ["x", "*"], ["over", "/"]])
      e = e.replace(new RegExp("\\b" + w + "\\b", "g"), s);
    const m = e.match(/\d+(?:\.\d+)?(?:\s*[-+*/]\s*\d+(?:\.\d+)?)+/);
    if (m) {
      // evaluate only digits and + - * / (left to right with normal precedence)
      const tokens = m[0].match(/\d+(?:\.\d+)?|[-+*/]/g);
      const stack = [parseFloat(tokens[0])];
      for (let i = 1; i < tokens.length; i += 2) {
        const op = tokens[i], v = parseFloat(tokens[i + 1]);
        if (op === "*") stack.push(stack.pop() * v);
        else if (op === "/") { if (v === 0) return "You can't divide by zero."; stack.push(stack.pop() / v); }
        else stack.push(op === "+" ? v : -v);
      }
      const result = stack.reduce((a, b) => a + b, 0);
      return `${m[0]} = ${(Math.round(result * 10000) / 10000).toLocaleString("en-IN")}`;
    }
    const p = e.match(/(\d+(?:\.\d+)?)\s*(?:%|percent)\s*of\s*(\d+(?:\.\d+)?)/);
    return p ? `${p[1]}% of ${p[2]} = ${(parseFloat(p[1]) * parseFloat(p[2]) / 100).toLocaleString("en-IN", { maximumFractionDigits: 2 })}` : null;
  }
  function convert(msg) {
    const m = msg.match(/(\d+(?:\.\d+)?)\s*([a-z]+)\s+(?:to|in|into)\s+([a-z]+)/);
    if (!m) return null;
    const v = parseFloat(m[1]), a = m[2], b = m[3], k = CONVERSIONS[a + ">" + b];
    if (k) return `${v} ${a} = ${(v * k).toFixed(2)} ${b}`;
    if (a[0] === "c" && b[0] === "f") return `${v}°C = ${(v * 9 / 5 + 32).toFixed(1)}°F`;
    if (a[0] === "f" && b[0] === "c") return `${v}°F = ${((v - 32) * 5 / 9).toFixed(1)}°C`;
    return null;
  }
  const billName = msg => Object.keys(S.bills).find(b => msg.includes(b.split(" ")[0]));

  function act(intent, message) {
    const msg = message.toLowerCase();
    const add = (what, amt) => S.transactions.unshift([today(), what, amt]);
    switch (intent) {
      // ---------------- banking ----------------
      case "balance": {
        const acc = account(msg);
        if (acc) return `Your **${acc}** balance is **${rupees(S.accounts[acc])}**.`;
        return `Savings: **${rupees(S.accounts.savings)}**\nChecking: **${rupees(S.accounts.checking)}**\nTotal: **${rupees(S.accounts.savings + S.accounts.checking)}**`;
      }
      case "transfer": {
        if (S.frozen) return "Your account is frozen, so transfers are blocked. Say 'unfreeze my account' to continue.";
        const amt = amount(msg);
        if (!amt) return "How much would you like to transfer, and to which account?";
        const to = /to (?:my )?saving/.test(msg) ? "savings" : /to (?:my )?(?:checking|current)/.test(msg) ? "checking" : null;
        if (!to) {
          const payee = after(msg, ["to"]) || "the recipient";
          S.accounts.savings -= amt; add(`Transfer to ${payee}`, -amt);
          return `Sent **${rupees(amt)}** to **${title(payee)}** from your savings. New savings balance: **${rupees(S.accounts.savings)}**.`;
        }
        const from = to === "savings" ? "checking" : "savings";
        if (S.accounts[from] < amt) return `Not enough money in ${from}: you have ${rupees(S.accounts[from])}.`;
        S.accounts[from] -= amt; S.accounts[to] += amt; add(`Transfer ${from} → ${to}`, -amt);
        return `Moved **${rupees(amt)}** from ${from} to ${to}.\nSavings: ${rupees(S.accounts.savings)} · Checking: ${rupees(S.accounts.checking)}`;
      }
      case "transactions":
        return "Your latest transactions:\n" + S.transactions.slice(0, 5).map(([d, w, a]) => `${d} · ${w} · ${rupees(a)}`).join("\n");
      case "spending_history": {
        const spent = -S.transactions.filter(t => t[2] < 0).reduce((s, t) => s + t[2], 0);
        return `You've spent **${rupees(spent)}** recently. The largest item was the electricity bill (${rupees(2340)}).`;
      }
      case "freeze_account":
        if (/unfreeze/.test(msg)) { S.frozen = false; return "Your account is active again."; }
        S.frozen = true; return "Done, your account is **frozen**. No payments or transfers will go through until you unfreeze it.";
      case "account_blocked":
        return S.frozen ? "Your account is blocked." : "Your account isn't blocked. Everything looks normal.";
      case "min_payment":
        return `The minimum payment on your credit card is **${rupees(S.bills["credit card"][0] * 0.05)}** (5% of ${rupees(S.bills["credit card"][0])}).`;
      case "bill_balance": case "bill_due": {
        const n = billName(msg);
        const names = n ? [n] : Object.keys(S.bills);
        return names.length ? names.map(b => `${title(b)}: ${rupees(S.bills[b][0])}, due ${S.bills[b][1]}`).join("\n") : "You have no unpaid bills.";
      }
      case "pay_bill": {
        const n = billName(msg);
        if (!n) return "Which bill would you like to pay: " + Object.keys(S.bills).join(", ") + "?";
        const amt = S.bills[n][0]; delete S.bills[n];
        S.accounts.savings -= amt; add(`${title(n)} bill`, -amt);
        return `Paid your **${n}** bill of **${rupees(amt)}**. New savings balance: ${rupees(S.accounts.savings)}.`;
      }
      case "interest_rate": return "Your savings account earns **3.5% a year**, paid quarterly.";
      case "routing": return "Your branch code (IFSC) is **DEMO0001234** and your account number ends in **4417**.";
      case "pin_change": return "For security, I've sent a one-time link to your registered mobile number to set a new PIN.";
      case "order_checks": return "A new cheque book with 25 leaves will reach your registered address in 5 to 7 working days.";
      case "report_fraud":
        S.frozen = true; return "I've **frozen your account** to stop further transactions and raised a fraud case. Our team will call you within 2 hours.";
      // ---------------- credit cards ----------------
      case "credit_limit": {
        const due = S.bills["credit card"] ? S.bills["credit card"][0] : 0;
        return `Your credit limit is **${rupees(S.creditLimit)}**, with ${rupees(S.creditLimit - due)} available.`;
      }
      case "credit_limit_change": return "You're eligible for an increase to ₹2,50,000. I've submitted the request; you'll hear back within 48 hours.";
      case "credit_score": return `Your credit score is **${S.creditScore}**, which is rated *very good*.`;
      case "improve_credit_score": return "To improve your score: pay every bill on time, keep card usage under 30% of the limit, avoid many new loan applications, and keep old accounts open.";
      case "rewards_balance": return `You have **${S.rewards.toLocaleString("en-IN")} reward points**, worth about ${rupees(S.rewards * 0.25)}.`;
      case "redeem_rewards": {
        if (!S.rewards) return "You have no reward points to redeem right now.";
        const v = S.rewards * 0.25; S.rewards = 0; return `Redeemed your points for a **${rupees(v)}** statement credit.`;
      }
      case "card_declined": return "Your card was declined because the transaction was flagged as unusual. I've cleared the flag, so please try again.";
      case "report_lost_card": case "damaged_card": case "new_card":
        return "I've blocked your old card and ordered a replacement. It will arrive in 5 to 7 working days.";
      case "replacement_card_duration": return "Replacement cards usually arrive in 5 to 7 working days.";
      case "expiration_date": return "Your card expires in **08/2029**.";
      case "apr": return "Your card's interest rate is 3.5% a month (42% a year) on unpaid balances.";
      case "international_fees": return "International transactions carry a 3.5% foreign currency markup.";
      case "application_status": return "Your card application is **approved**. The card will be dispatched within 3 working days.";
      // ---------------- utility ----------------
      case "time": {
        const place = Object.keys(ZONES).find(p => msg.includes(p));
        if (place) {
          const now = new Date(Date.now() + ZONES[place] * 3600000);
          return `It's **${now.toLocaleTimeString("en-IN", { timeZone: "UTC", hour: "2-digit", minute: "2-digit" }).toUpperCase()}** in ${title(place)}.`;
        }
        return `It's **${new Date().toLocaleTimeString("en-IN", { timeZone: "Asia/Kolkata", hour: "2-digit", minute: "2-digit" }).toUpperCase()}** (India Standard Time).`;
      }
      case "date":
        return `Today is **${new Date().toLocaleDateString("en-IN", { timeZone: "Asia/Kolkata", weekday: "long", day: "numeric", month: "long", year: "numeric" })}**.`;
      case "timer": {
        const d = duration(msg);
        if (!d) return "How long should the timer run?";
        S.timers.push(d); return `Timer set for **${d[0]} ${d[1]}${d[0] !== 1 ? "s" : ""}**.`;
      }
      case "alarm": {
        const c = clock(msg);
        if (!c) return S.alarms.length ? "Your alarms: " + S.alarms.join(", ") : "What time should I set the alarm for?";
        S.alarms.push(c); return `Alarm set for **${c}**.`;
      }
      case "calculator": return calculate(msg) || "Tell me the calculation, for example 'what is 245 times 12'.";
      case "measurement_conversion": return convert(msg) || "Tell me what to convert, for example '5 km to miles' or '30 celsius to fahrenheit'.";
      case "flip_coin": return `It's **${pick(["heads", "tails"])}**!`;
      case "roll_dice": return `You rolled a **${1 + Math.floor(Math.random() * 6)}**.`;
      case "spelling": {
        const word = msg.replace(/.*\b(?:spell|spelling of|spelled)\s+/, "").replace(/[?\s]+$/, "").trim();
        return word ? `**${word}** is spelled: ${Array.from(word.toUpperCase()).join("-")}` : "Which word should I spell?";
      }
      case "weather": return "It's 27°C and sunny in Pune, with a light breeze. (Demo data: a real assistant would call a weather service here.)";
      case "find_phone": return "Your phone is ringing at full volume now.";
      case "share_location": return "Your live location is shared for 1 hour.";
      case "make_call": return `Calling ${title(after(msg, ["call", "dial", "ring"]) || "that contact")} now.`;
      case "text": return "Message sent.";
      case "definition": {
        const word = msg.replace(/.*\b(?:mean|meaning of|define|definition of)\s+/, "").replace(/[?\s]+$/, "");
        return `I'd look up **${word}** in a dictionary service here.`;
      }
      // ---------------- travel ----------------
      case "exchange_rate": {
        const cur = Object.keys(RATES).find(c => msg.includes(c)) || "usd";
        const amt = amount(msg) || 1;
        return `${amt} ${CODES[cur] || cur.toUpperCase()} = **${rupees(amt * RATES[cur])}** (demo rate).`;
      }
      case "timezone": {
        const place = Object.keys(ZONES).find(p => msg.includes(p));
        if (!place) return "Which city's time zone would you like?";
        const diff = ZONES[place] - 5.5;
        return `${title(place)} is ${Math.abs(diff)} hours ${diff > 0 ? "ahead of" : "behind"} India.`;
      }
      case "book_flight": return `I found 3 flights to **${title(after(msg, ["to"]) || "your destination")}**. The cheapest is ₹4,850 at 7:15 AM. Shall I book it?`;
      case "book_hotel": return `Top pick in **${title(after(msg, ["in", "at"]) || "that city")}**: a 4-star hotel at ₹3,900 a night with free breakfast. Shall I book it?`;
      case "flight_status": return "Your flight is **on time**, departing 6:40 PM from gate 22.";
      case "travel_suggestion": return "Popular right now: Goa for beaches, Manali for snow, Jaipur for history, and Coorg for a quiet weekend.";
      case "plug_type": return "Most of Europe uses type C and F plugs, the UK uses type G, and the United States uses type A and B. India uses types C, D and M.";
      case "carry_on": return "Most Indian airlines allow one 7 kg cabin bag plus a small personal item.";
      case "car_rental": return "A compact car is available from ₹1,800 a day. Shall I reserve one?";
      // ---------------- kitchen and dining ----------------
      case "calories": case "nutrition_info": {
        const food = Object.keys(CALORIES).find(f => msg.includes(f));
        return food ? `One serving of **${food}** has about **${CALORIES[food]} calories**.` : "Which food would you like to know about?";
      }
      case "recipe": {
        const dish = Object.keys(RECIPES).find(r => msg.includes(r) || msg.includes(r.split(" ")[0]));
        return dish ? `**${title(dish)}:** ${RECIPES[dish]}` : "I can help with paneer butter masala, pasta, omelette or dal. Which one?";
      }
      case "meal_suggestion": return "How about rajma chawal for lunch, or a quick vegetable pulao if you're short on time?";
      case "restaurant_reservation": return "Table for 2 booked at 8 PM tonight. You'll get a confirmation message shortly.";
      case "restaurant_suggestion": return "Highly rated nearby: Vaishali for South Indian, Malaka Spice for Asian, and Shabree for a Maharashtrian thali.";
      // ---------------- home ----------------
      case "shopping_list": case "shopping_list_update": case "todo_list": case "todo_list_update": {
        const shopping = intent.startsWith("shopping");
        const list = shopping ? S.shopping : S.todo;
        const item = listItem(msg, shopping ? "shopping|grocery" : "to-do|todo|to do|task");
        if (intent.endsWith("_update") && item) {
          if (/\b(remove|delete|take)\b/.test(msg)) {
            const i = list.indexOf(item); if (i >= 0) list.splice(i, 1);
            return `Removed **${item}**. Your list: ${list.join(", ") || "empty"}`;
          }
          list.push(item); return `Added **${item}**. Your list: ${list.join(", ")}`;
        }
        return "Your list: " + (list.join(", ") || "empty");
      }
      case "reminder": case "reminder_update": {
        const what = /remind me/.test(msg) ? msg.replace(/.*\bremind me (?:to )?/, "") : null;
        if (intent === "reminder_update" && what) { S.reminders.push(what); return `I'll remind you to **${what}**.`; }
        return S.reminders.length ? "Your reminders: " + S.reminders.join("; ") : "You have no reminders yet.";
      }
      case "calendar_update": S.calendar.push(message); return "Added to your calendar.";
      case "calendar": return S.calendar.length ? "On your calendar: " + S.calendar.join("; ") : "Your calendar is clear today.";
      // ---------------- work ----------------
      case "payday": return "Your next salary credit is on **1 December**.";
      case "pto_balance": case "pto_used": return "You have **12 days** of paid leave left this year and have used 9.";
      case "next_holiday": return "The next holiday is **Christmas, 25 December**.";
      case "meeting_schedule": return "Today: team stand-up at 10:00 AM and project review at 3:30 PM.";
      // ---------------- names ----------------
      case "change_user_name": case "user_name": {
        const m = msg.match(/(?:call me|my name is|name to)\s+([a-z]+)/);
        if (m && (intent === "change_user_name" || /call me/.test(msg))) { S.name = title(m[1]); return `Nice to meet you, **${S.name}**!`; }
        if (intent === "user_name") return S.name ? `Your name is **${S.name}**.` : "You haven't told me your name. Say 'call me' and your name.";
        return null;
      }
      case "greeting": return S.name ? `Hello ${S.name}! How can I help you today?` : null;
    }
    return null;
  }

  function reply(intent, domain, message) {
    if (intent === "oos")
      return "Sorry, that's outside what I can help with. I handle banking, credit cards, travel, work, home, kitchen and dining, cars and commuting, utilities and small talk.";
    try {
      const answer = act(intent, message);
      if (answer) return answer;
    } catch (error) { console.error("Action failed:", error); }
    if (SMALL_TALK[intent]) return SMALL_TALK[intent];
    return `Got it, you'd like help with **${readable(intent)}**. I would now pass this to ${SERVICE[domain] || "the right service"}.`;
  }

  root.Assistant = { reply, reset: () => { S = freshState(); } };
  if (typeof module !== "undefined") module.exports = root.Assistant;
})(typeof window !== "undefined" ? window : globalThis);
