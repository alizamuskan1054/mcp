from fastmcp import FastMCP
from pytrends.request import TrendReq

mcp = FastMCP("google-trends")

@mcp.tool()
def get_interest_over_time(keyword: str, geo: str = "PK") -> str:
    """Get search interest trend for a keyword over the past 12 months. geo='PK' for Pakistan, 'US' for USA, '' for worldwide"""
    pytrends = TrendReq(hl="en-US", tz=360)
    pytrends.build_payload([keyword], timeframe="today 12-m", geo=geo)
    data = pytrends.interest_over_time()
    if data.empty:
        return f"No data found for '{keyword}'"
    return data[[keyword]].to_string()

if __name__ == "__main__":
    mcp.run()