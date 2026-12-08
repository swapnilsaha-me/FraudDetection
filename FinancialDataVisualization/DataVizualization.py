#!/usr/bin/env python3
"""Entry point for 10 modules / 73 figures. Example:
python DataVizualization.py --data-dir /data/full --out figures --modules 4 5 6
"""
import argparse, importlib
from viz_common import VizContext

MODULES={
 1:'modules.module01_overview',2:'modules.module02_customers',
 3:'modules.module03_transactions',4:'modules.module04_currencies',
 5:'modules.module05_transaction_types',6:'modules.module06_currency_type',
 7:'modules.module07_credit_cards',8:'modules.module08_bank_accounts',
 9:'modules.module09_international',10:'modules.module10_relationships'
}

def main():
    parser=argparse.ArgumentParser(description='Financial synthetic data visualization')
    parser.add_argument('--data-dir',required=True,help='Directory containing generated CSV files')
    parser.add_argument('--out',default='visualization_output')
    parser.add_argument('--modules',nargs='+',type=int,choices=range(1,11),default=list(range(1,11)))
    parser.add_argument('--threads',type=int,default=4)
    parser.add_argument('--sample-size',type=int,default=50000)
    args=parser.parse_args()
    ctx=VizContext(args.data_dir,args.out,args.threads,args.sample_size)
    print('Available datasets:',', '.join(sorted(ctx.available)))
    try:
        for number in args.modules:
            print(f'\n=== Module {number:02d} ===')
            importlib.import_module(MODULES[number]).run(ctx)
    finally:ctx.finalize()

if __name__=='__main__':main()
