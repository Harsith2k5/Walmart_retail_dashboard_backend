from flask import Flask, request, jsonify
from flask_cors import CORS
import requests
import pandas as pd
import numpy as np
import feedparser
from pytrends.request import TrendReq
from textblob import TextBlob
from serpapi import GoogleSearch
from googleapiclient.discovery import build
import traceback
from openai import OpenAI 
import os

app = Flask(__name__)

# Define exactly which frontends are allowed to access this backend
allowed_origins = [
    "http://127.0.0.1:5500",            # VS Code Live Server (Local testing)
    "http://127.0.0.1:5501",
    "https://walmart-retail-frontend.vercel.app",
    "http://localhost:3000",            # Standard Node/React local port
    "http://localhost:8000",            # Standard Python local port
    "https://your-frontend-site.com"    # REPLACE THIS with your actual live frontend URL later (Vercel, GitHub Pages, etc.)
]

# Apply the restrictions
CORS(app, origins=allowed_origins)

# =====================================================
# CONFIG 
# =====================================================

SERP_API_KEY = os.environ.get("SERP_API_KEY")
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
YOUTUBE_API_KEY = os.environ.get("YOUTUBE_API_KEY")
OPENWEATHER_API_KEY = os.environ.get("OPENWEATHER_API_KEY")
CITY = "Chennai"

def fetch_google_trends(product):
    pytrends = TrendReq(hl='en-US', tz=330)
    pytrends.build_payload([product], timeframe='today 1-m')
    data = pytrends.interest_over_time()
    if not data.empty:
        data = data.reset_index()
        data['date'] = data['date'].astype(str)
        if 'isPartial' in data.columns:
            data = data.drop(columns=['isPartial'])
        return data
    return pd.DataFrame()

def scrape_market_prices(product):
    params = {"engine": "google_shopping", "q": product, "api_key": SERP_API_KEY}
    search = GoogleSearch(params)
    results = search.get_dict()
    shopping_results = results.get("shopping_results", [])
    
    product_data = []
    for item in shopping_results[:10]:
        # Default to "In Stock" if SerpAPI leaves it blank
        raw_avail = item.get("availability")
        avail = "In Stock" if not raw_avail else raw_avail

        product_data.append({
            "title": item.get("title", "Unknown"),
            "price": item.get("price", "$0"),
            "source": item.get("source", "Unknown"),
            "delivery": item.get("delivery", "Unknown"),
            "availability": avail
        })
    return pd.DataFrame(product_data)

def generate_price_analytics(market_data):
    if market_data.empty: return {}
    market_data["numeric_price"] = market_data["price"].astype(str).str.replace("$", "", regex=False).str.replace(",", "", regex=False).str.split().str[0]
    market_data["numeric_price"] = pd.to_numeric(market_data["numeric_price"], errors="coerce")
    valid_data = market_data.dropna(subset=["numeric_price"])
    if valid_data.empty: return {}
    
    return {
        "average_price": round(valid_data["numeric_price"].mean(), 2),
        "lowest_price": round(valid_data["numeric_price"].min(), 2),
        "highest_price": round(valid_data["numeric_price"].max(), 2)
    }

def generate_delivery_analytics(market_data):
    if market_data.empty: return market_data
    delivery_scores = []
    for delivery in market_data["delivery"]:
        if pd.isna(delivery) or delivery == "Unknown":
            score = "UNKNOWN"
        else:
            lower = str(delivery).lower()
            if any(x in lower for x in ["same day", "next-day", "next day"]): score = "EXCELLENT"
            elif any(x in lower for x in ["tomorrow", "1 day", "2 day", "delivery by"]): score = "GOOD"
            elif any(x in lower for x in ["5 day", "6 day", "7 day"]): score = "RISK"
            else: score = "NORMAL"
        delivery_scores.append(score)
    market_data["delivery_score"] = delivery_scores
    return market_data

def fetch_weather(city_name="Chennai"):
    try:
        url = f"https://api.openweathermap.org/data/2.5/weather?q={city_name}&appid={OPENWEATHER_API_KEY}&units=metric"
        res = requests.get(url).json()
        if "main" in res:
            return {"temperature": res["main"]["temp"], "condition": res["weather"][0]["main"]}
    except: pass
    return {"temperature": 25, "condition": "Clear"}

def scrape_google_news():
    try:
        url = "https://news.google.com/rss/search?q=retail+supply+chain"
        feed = feedparser.parse(url)
        return [{"headline": entry.title, "link": entry.link} for entry in feed.entries[:5]]
    except: return []

def fetch_supply_chain_risk():
    try:
        url = "https://news.google.com/rss/search?q=global+shipping+delays+OR+fuel+prices+OR+port+congestion"
        feed = feedparser.parse(url)
        return [{"headline": entry.title, "link": entry.link} for entry in feed.entries[:5]]
    except: return []

def fetch_youtube_hype(product):
    try:
        youtube = build("youtube", "v3", developerKey=YOUTUBE_API_KEY)
        request = youtube.search().list(q=product, part="snippet", maxResults=5, type="video", order="viewCount")
        response = request.execute()
        return [{"title": item["snippet"]["title"], "channel": item["snippet"]["channelTitle"]} for item in response.get("items", [])]
    except: return []

def generate_sentiment_analysis(market_df, youtube_list):
    try:
        combined_titles = market_df["title"].tolist() + [vid["title"] for vid in youtube_list]
        positive = 0
        negative = 0
        for text in combined_titles:
            polarity = TextBlob(str(text)).sentiment.polarity
            if polarity > 0: positive += 1
            elif polarity < 0: negative += 1
        
        total = max(len(combined_titles), 1)
        return {"positive_pct": round((positive/total)*100), "negative_pct": round((negative/total)*100)}
    except: return {"positive_pct": 50, "negative_pct": 0}

def generate_operational_alerts(weather, market_df, news_list, supply_list):
    alerts = []
    if weather["condition"].lower() in ["rain", "storm", "thunderstorm"]:
        alerts.append({"severity": "HIGH", "message": "Weather disrupting local logistics."})
    
    out_of_stock = sum(1 for a in market_df["availability"] if "out of stock" in str(a).lower())
    if out_of_stock > 2:
        alerts.append({"severity": "HIGH", "message": f"{out_of_stock} competitors facing stockouts."})
        
    for news in supply_list[:2]:
        alerts.append({"severity": "MEDIUM", "message": f"Risk: {news['headline'][:60]}..."})
    return alerts

# =====================================================
# API ROUTE
# =====================================================
@app.route('/api/analyze', methods=['GET'])
def analyze_product():
    product = request.args.get('product', 'Laptop')
    location = request.args.get('location', 'Chennai') # GET DYNAMIC LOCATION
    print(f"Running full pipeline for: {product} in {location}")
    
    try:
        weather = fetch_weather(location) # PASS LOCATION
        news_data = scrape_google_news()
        supply_chain_data = fetch_supply_chain_risk()
        youtube_data = fetch_youtube_hype(product)
        
        market_df = scrape_market_prices(product)
        market_df = generate_delivery_analytics(market_df)
        price_analytics = generate_price_analytics(market_df)
        
        sentiment_data = generate_sentiment_analysis(market_df, youtube_data)
        alerts = generate_operational_alerts(weather, market_df, news_data, supply_chain_data)
        
        try:
            trends_df = fetch_google_trends(product)
            trends_list = trends_df.to_dict(orient='records') if not trends_df.empty else []
        except: trends_list = []

        # Format DF for JSON
        market_df = market_df.replace({np.nan: None})
        market_list = market_df.to_dict(orient='records')

        return jsonify({
            "status": "success",
            "product": product,
            "weather": weather,
            "price_analytics": price_analytics,
            "market_data": market_list,
            "trends": trends_list,
            "youtube_data": youtube_data,
            "sentiment": sentiment_data,
            "alerts": alerts,
            "news": news_data
        })

    except Exception as e:
        print("ERROR:", traceback.format_exc())
        return jsonify({"status": "error", "message": str(e)}), 500

@app.route('/api/ai-report', methods=['POST'])
def generate_ai_report():
    try:
        data = request.json
        client = OpenAI(api_key=OPENAI_API_KEY)
        
        prompt = f"""
        Act as a Walmart Retail Intelligence Analyst. Review this real-time scraped dashboard data for '{data.get('product')}'.
        Write a concise, highly professional executive summary (under 150 words) detailing:
        1. The competitive pricing landscape.
        2. Supply chain / weather risks.
        3. A final strategic recommendation.
        Data context: Avg Price: ${data['price_analytics'].get('average_price')}, Sentiment: {data['sentiment']['positive_pct']}%.
        """
        
        response = client.chat.completions.create(
            model="gpt-3.5-turbo", # Change to gpt-4 if you prefer
            messages=[{"role": "user", "content": prompt}],
            max_tokens=250
        )
        return jsonify({"status": "success", "report": response.choices[0].message.content})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    print(f"Starting Walmart Retail Intel Server on port {port}...")
    # host='0.0.0.0' is required for Render to route external traffic to your app
    app.run(host='0.0.0.0', port=port)
