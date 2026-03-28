from binance_historical_data import BinanceDataDumper

def main():
    data_dumper = BinanceDataDumper(
        path_dir_where_to_dump="C:/Users/bhard/OneDrive/Desktop/RL/data",
        asset_class="spot", 
        data_type="klines",
        data_frequency="4h"
    )

    data_dumper.dump_data(
        tickers=["BTCUSDT"]
    )

if __name__ == "__main__":
    main()
