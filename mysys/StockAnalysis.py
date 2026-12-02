import os
import pandas as pd
import numpy as np
import datetime
import sqlite3

from talib.abstract import *
from .StockChartPatterns import StockChartPatterns
from collections import defaultdict

import io
import base64
import matplotlib.pyplot as plt
import matplotlib
import mplfinance as mpf
import json
import openai
import re
import math

from openai import OpenAI
from dotenv import load_dotenv, find_dotenv
from PIL import Image

##### 【公用函式】 來源 ： https://www.cnblogs.com/Rosaany/p/15561918.html #####
def get_monday_to_sunday(today, weekly=0):
    last = weekly * 7
    today = datetime.datetime.strptime(str(today), "%Y-%m-%d")
    monday = datetime.datetime.strftime(today - datetime.timedelta(today.weekday() - last), "%Y-%m-%d")
    monday_ = datetime.datetime.strptime(monday, "%Y-%m-%d")
    sunday = datetime.datetime.strftime(monday_ + datetime.timedelta(monday_.weekday() + 6), "%Y-%m-%d")
    return monday, sunday

##### 【公用函式】 日期轉索引 #####
def date_to_index(df_in,date_in) :
    number_array = df_in.index == date_in
    idx = 0
    for number_index in number_array :
        if number_index == True :
            break
        idx = idx + 1
    return idx
    
###### 【公用函式】 來源 ： https://stackoverflow.com/questions/73604477/i-am-trying-to-crop-an-image-to-remove-extra-space-in-python #####
def get_first_last(mask, axis: int):
    """ Find the first and last index of non-zero values along an axis in `mask` """
    mask_axis = np.argmax(mask, axis=axis) > 0
    a = np.argmax(mask_axis)
    b = len(mask_axis) - np.argmax(mask_axis[::-1])
    return int(a), int(b)

def crop_borders(img, crop_color):
    np_img = np.array(img)
    mask = (np_img != crop_color)[..., 0]   # compute a mask
    x0, x1 = get_first_last(mask, 0)        # find boundaries along x axis
    y0, y1 = get_first_last(mask, 1)        # find boundaries along y axis
    return img.crop((x0, y0, x1, y1)) 

##### 【內部函式】 型態識別除錯訊息輸出 #####
def pattern_recognition_debug_print(msg,debug=False) :
    if debug is True :
        print("ＤＥＢＵＧ ： {}".format(msg))

##### 【內部函式】 基於轉折點的型態識別之後處理程序 #####
def pattern_post_processing( prices , pattern_name, pattern_window ,debug = False) :
    
    # 回傳值
    pattern_return_dict = None
    
    if pattern_name == '雙重頂' or pattern_name == '雙重底' or pattern_name == '三重頂' or pattern_name == '三重底' or pattern_name == '頭肩頂' or pattern_name == '頭肩底' :
        
        pattern_first_date_idx  = pattern_window.iloc[0].name
        pattern_start_date_idx  = pattern_window.iloc[1].name
        pattern_end_date_idx    = pattern_window.iloc[-1].name
        
        is_valid_top_bottom     = True
        
        is_breakout             = False
        
        neckline_start_date     = None
        neckline_end_date       = None
        neckline_start_price    = None
        neckline_end_price      = None
        
        pattern_type_char       = ''
        if '頂' in pattern_name :
            pattern_type_char = '頂'
        elif '底' in pattern_name :
            pattern_type_char = '底'
        
        target_price            = None 
        
        if pattern_name == '雙重頂' or pattern_name == '雙重底':
            
            neckline_index   = [ 2]
            top_bottom_index = [ 1, 3]
            
            neckline_price          = pattern_window.iloc[neckline_index[0]]['Price']
            for idx in range(pattern_first_date_idx,pattern_start_date_idx) :
                if pattern_type_char == '頂' :
                    if prices.iloc[idx]['Close'] > neckline_price or prices.iloc[idx]['Open'] > neckline_price :
                        neckline_start_date  = prices.iloc[idx].name.strftime("%Y-%m-%d")
                        neckline_start_price = neckline_price
                        break
                    else :
                        pass
                elif pattern_type_char == '底' :
                    if prices.iloc[idx]['Close'] < neckline_price or prices.iloc[idx]['Open'] < neckline_price :
                        neckline_start_date  = prices.iloc[idx].name.strftime("%Y-%m-%d")
                        neckline_start_price = neckline_price
                        break
                    else :
                        pass
            for idx in range(pattern_end_date_idx,date_to_index(prices,prices.iloc[-1].name)) :
                if pattern_type_char == '頂' :
                    if prices.iloc[idx]['Close'] < neckline_price or prices.iloc[idx]['Open'] < neckline_price :
                        neckline_end_date  = prices.iloc[idx].name.strftime("%Y-%m-%d")
                        neckline_end_price = neckline_price
                        break
                    elif prices.iloc[idx]['Close'] > max(pattern_window.iloc[top_bottom_index[0]]['Price'],pattern_window.iloc[top_bottom_index[1]]['Price']) :
                        pattern_recognition_debug_print('  ╳ 無效的頭部型態！',debug=debug)
                        is_valid_top_bottom = False
                        break
                    else :
                        pass
                elif pattern_type_char == '底' :
                    if prices.iloc[idx]['Close'] > neckline_price or prices.iloc[idx]['Open'] > neckline_price :
                        neckline_end_date  = prices.iloc[idx].name.strftime("%Y-%m-%d")
                        neckline_end_price = neckline_price
                        break
                    elif prices.iloc[idx]['Close'] < min(pattern_window.iloc[top_bottom_index[0]]['Price'],pattern_window.iloc[top_bottom_index[1]]['Price']) :
                        pattern_recognition_debug_print('  ╳ 無效的底部型態！',debug=debug)
                        is_valid_top_bottom = False
                        break
                    else :
                        pass
            if neckline_end_date is None or neckline_end_price is None :
                # 型態進行中
                neckline_end_date  = prices.iloc[-1].name.strftime("%Y-%m-%d")
                neckline_end_price = neckline_price
            else :
                # 型態已跌破／突破
                is_breakout = True
        elif pattern_name == '三重頂' or pattern_name == '三重底' or pattern_name == '頭肩頂' or pattern_name == '頭肩底' :
            
            neckline_index   = [ 2, 4]
            top_bottom_index = [ 1, 3, 5]
            
            neckline_x = [date_to_index(prices,pattern_window.iloc[neckline_index[0]]['Date']),date_to_index(prices,pattern_window.iloc[neckline_index[1]]['Date'])]
            neckline_y = [pattern_window.iloc[neckline_index[0]]['Price'],pattern_window.iloc[neckline_index[1]]['Price']]
            neckline_slope,neckline_intercept = np.polyfit(neckline_x,neckline_y,1)
                    
            for idx in range(pattern_first_date_idx,pattern_start_date_idx) :
                on_nickline_price = neckline_slope * idx + neckline_intercept
                if pattern_type_char == '頂' :
                    if prices.iloc[idx]['Close'] > on_nickline_price or prices.iloc[idx]['Open'] > on_nickline_price :
                        neckline_start_date  = prices.iloc[idx].name.strftime("%Y-%m-%d")
                        neckline_start_price = on_nickline_price
                        break
                    else :
                        pass
                elif pattern_type_char == '底' :
                    if prices.iloc[idx]['Close'] < on_nickline_price or prices.iloc[idx]['Open'] < on_nickline_price :
                        neckline_start_date  = prices.iloc[idx].name.strftime("%Y-%m-%d")
                        neckline_start_price = on_nickline_price
                        break
                    else :
                        pass
            for idx in range(pattern_end_date_idx,date_to_index(prices,prices.iloc[-1].name)) :
                on_nickline_price = neckline_slope * idx + neckline_intercept
                if pattern_type_char == '頂' :
                    if prices.iloc[idx]['Close'] < on_nickline_price or prices.iloc[idx]['Open'] < on_nickline_price :
                        neckline_end_date  = prices.iloc[idx].name.strftime("%Y-%m-%d")
                        neckline_end_price = on_nickline_price
                        break
                    elif prices.iloc[idx]['Close'] > max(pattern_window.iloc[top_bottom_index[0]]['Price'],pattern_window.iloc[top_bottom_index[1]]['Price'],pattern_window.iloc[top_bottom_index[2]]['Price']) :
                        pattern_recognition_debug_print('  ╳ 無效的頭部型態！',debug=debug)
                        is_valid_top_bottom = False
                        break
                    else :
                        pass
                elif pattern_type_char == '底' :
                    if prices.iloc[idx]['Close'] > on_nickline_price or prices.iloc[idx]['Open'] > on_nickline_price :
                        neckline_end_date  = prices.iloc[idx].name.strftime("%Y-%m-%d")
                        neckline_end_price = on_nickline_price
                        break
                    elif prices.iloc[idx]['Close'] < min(pattern_window.iloc[top_bottom_index[0]]['Price'],pattern_window.iloc[top_bottom_index[1]]['Price'],pattern_window.iloc[top_bottom_index[2]]['Price']) :
                        pattern_recognition_debug_print('  ╳ 無效的底部型態！',debug=debug)
                        is_valid_top_bottom = False
                        break
                    else :
                        pass
            if neckline_end_date is None or neckline_end_price is None :
                # 型態進行中
                neckline_end_date  = prices.iloc[-1].name.strftime("%Y-%m-%d")
                neckline_end_price = neckline_slope * date_to_index(prices,prices.iloc[-1].name) + neckline_intercept
            else :
                # 型態已跌破／突破
                is_breakout = True
        
        if is_valid_top_bottom is True :
            # 確認頸線是否存在
            if neckline_start_date is None or neckline_end_date is None or neckline_start_price is None or neckline_end_price is None :
                pattern_recognition_debug_print('  ╳ 找不到頸線？',debug=debug)
            else :
                # 計算目標價
                if pattern_type_char == '頂' :
                    top_point = pattern_window.iloc[top_bottom_index[0]]
                    for idx in range(1,len(top_bottom_index)) :
                        if pattern_window.iloc[top_bottom_index[idx]]['Price'] > top_point['Price'] :
                            top_point = pattern_window.iloc[top_bottom_index[idx]]
                    if pattern_name == '雙重頂' :
                        target_price      = neckline_price - (top_point['Price'] - neckline_price)
                        on_nickline_price = neckline_price
                    elif pattern_name == '三重頂' or pattern_name == '頭肩頂' :
                        on_nickline_price = neckline_slope * date_to_index(prices,top_point['Date']) + neckline_intercept
                        target_price      = neckline_end_price - (top_point['Price'] - on_nickline_price)
                elif pattern_type_char == '底' :
                    bottom_point = pattern_window.iloc[top_bottom_index[0]]
                    for idx in range(1,len(top_bottom_index)) :
                        if pattern_window.iloc[top_bottom_index[idx]]['Price'] < bottom_point['Price'] :
                            bottom_point = pattern_window.iloc[top_bottom_index[idx]]
                    if pattern_name == '雙重底' :
                        target_price      = (neckline_price - bottom_point['Price']) + neckline_price
                        on_nickline_price = neckline_price
                    elif pattern_name == '三重底' or pattern_name == '頭肩底' :
                        on_nickline_price = neckline_slope * date_to_index(prices,bottom_point['Date']) + neckline_intercept
                        target_price      = (on_nickline_price - bottom_point['Price']) + neckline_end_price
                # 建立型態資料
                if pattern_type_char == '頂' :
                    pattern_data_dict   = {
                        'neckline_start_date':neckline_start_date,'neckline_end_date':neckline_end_date,
                        'neckline_start_price':neckline_start_price,'neckline_end_price':neckline_end_price,
                        'top_point_date' : top_point['Date'] , 'top_point_price' : top_point['Price'], 'on_nickline_price':on_nickline_price,
                        'target_price' : target_price,'is_breakout' : is_breakout,
                        'window':pattern_window
                                          }
                elif pattern_type_char == '底' :
                    pattern_data_dict   = {
                        'neckline_start_date':neckline_start_date,'neckline_end_date':neckline_end_date,
                        'neckline_start_price':neckline_start_price,'neckline_end_price':neckline_end_price,
                        'bottom_point_date' : bottom_point['Date'] , 'bottom_point_price' : bottom_point['Price'], 'on_nickline_price':on_nickline_price,
                        'target_price' : target_price,'is_breakout' : is_breakout,
                        'window':pattern_window
                                          }
                pattern_return_dict = {'類型' : '反轉型態', '型態' : pattern_name, '資料' : pattern_data_dict}
    elif pattern_name == '三角形' : 
        
        pattern_end_date_idx        = pattern_window.iloc[-1].name
        
        resistance_line_index       = [0,4]
        support_line_idx            = [1,3]
        
        resistance_line_start_date  = pattern_window.iloc[0]['Date'].strftime("%Y-%m-%d")
        resistance_line_end_date    = pattern_window.iloc[-1]['Date'].strftime("%Y-%m-%d")
        resistance_line_x           = [date_to_index(prices,pattern_window.iloc[resistance_line_index[0]]['Date']),date_to_index(prices,pattern_window.iloc[resistance_line_index[1]]['Date'])]
        resistance_line_y           = [pattern_window.iloc[resistance_line_index[0]]['Price'],pattern_window.iloc[resistance_line_index[1]]['Price']]
        resistance_line_slope,resistance_line_intercept = np.polyfit(resistance_line_x,resistance_line_y,1)
        resistance_line_start_price = resistance_line_slope * date_to_index(prices,resistance_line_start_date) + resistance_line_intercept
        resistance_line_end_price   = resistance_line_slope * date_to_index(prices,resistance_line_end_date) + resistance_line_intercept
                
        support_line_start_date     = resistance_line_start_date
        support_line_end_date       = resistance_line_end_date
        support_line_x              = [date_to_index(prices,pattern_window.iloc[support_line_idx[0]]['Date']),date_to_index(prices,pattern_window.iloc[support_line_idx[1]]['Date'])]
        support_line_y              = [pattern_window.iloc[support_line_idx[0]]['Price'],pattern_window.iloc[support_line_idx[1]]['Price']]
        support_line_slope,support_line_intercept = np.polyfit(support_line_x,support_line_y,1)
        support_line_start_price    = support_line_slope * date_to_index(prices,support_line_start_date) + support_line_intercept
        support_line_end_price      = support_line_slope * date_to_index(prices,support_line_end_date) + support_line_intercept
        
        is_valid_triangle = True
        if support_line_end_price > resistance_line_end_price :
            pattern_recognition_debug_print('  ╳ 無效的三角形型態！',debug=debug)
            is_valid_triangle = False
        else :
            # 趨勢線向後延伸
            for idx in range(pattern_end_date_idx+1,date_to_index(prices,prices.iloc[-1].name)) :
                tmp_resistance_price      = resistance_line_slope * idx + resistance_line_intercept
                tmp_support_price         = support_line_slope * idx + support_line_intercept
                
                resistance_line_end_date  = prices.iloc[idx].name.strftime("%Y-%m-%d")
                resistance_line_end_price = tmp_resistance_price
                support_line_end_date     = resistance_line_end_date
                support_line_end_price    = tmp_support_price
                
                if prices.iloc[idx]['Close'] > tmp_resistance_price or prices.iloc[idx]['Open'] > tmp_resistance_price or \
                  prices.iloc[idx]['Close'] < tmp_support_price or prices.iloc[idx]['Open'] < tmp_support_price :
                    break
        if is_valid_triangle is True :
            # 建立型態資料
            pattern_data_dict = {'resistance_line_start_date' : resistance_line_start_date , 'resistance_line_end_date' : resistance_line_end_date , \
                                 'resistance_line_start_price' : resistance_line_start_price, 'resistance_line_end_price' : resistance_line_end_price, \
                                 'support_line_start_date' : support_line_start_date, 'support_line_end_date' : support_line_end_date, \
                                 'support_line_start_price' : support_line_start_price , 'support_line_end_price' : support_line_end_price, \
                                 'window':pattern_window}
            pattern_return_dict = {'類型' : '盤整型態', '型態' : pattern_name, '資料' : pattern_data_dict}
    elif pattern_name == '上升楔形' or pattern_name == '下降楔形' :
        
        pattern_end_date_idx        = pattern_window.iloc[-1].name
        
        if pattern_name == '上升楔形' :
            resistance_line_index   = [1,3]
            support_line_idx        = [0,2]
        else :
            resistance_line_index   = [0,2]
            support_line_idx        = [1,3]
        
        resistance_line_start_date  = pattern_window.iloc[0]['Date'].strftime("%Y-%m-%d")
        resistance_line_end_date    = pattern_window.iloc[-1]['Date'].strftime("%Y-%m-%d")
        resistance_line_x           = [date_to_index(prices,pattern_window.iloc[resistance_line_index[0]]['Date']),date_to_index(prices,pattern_window.iloc[resistance_line_index[1]]['Date'])]
        resistance_line_y           = [pattern_window.iloc[resistance_line_index[0]]['Price'],pattern_window.iloc[resistance_line_index[1]]['Price']]
        resistance_line_slope,resistance_line_intercept = np.polyfit(resistance_line_x,resistance_line_y,1)
        resistance_line_start_price = resistance_line_slope * date_to_index(prices,resistance_line_start_date) + resistance_line_intercept
        resistance_line_end_price   = resistance_line_slope * date_to_index(prices,resistance_line_end_date) + resistance_line_intercept
                
        support_line_start_date     = resistance_line_start_date
        support_line_end_date       = resistance_line_end_date
        support_line_x              = [date_to_index(prices,pattern_window.iloc[support_line_idx[0]]['Date']),date_to_index(prices,pattern_window.iloc[support_line_idx[1]]['Date'])]
        support_line_y              = [pattern_window.iloc[support_line_idx[0]]['Price'],pattern_window.iloc[support_line_idx[1]]['Price']]
        support_line_slope,support_line_intercept = np.polyfit(support_line_x,support_line_y,1)
        support_line_start_price    = support_line_slope * date_to_index(prices,support_line_start_date) + support_line_intercept
        support_line_end_price      = support_line_slope * date_to_index(prices,support_line_end_date) + support_line_intercept
        
        is_valid_wedge = True
        if support_line_start_price > resistance_line_start_price :
            pattern_recognition_debug_print('  ╳ 無效的楔形型態！',debug=debug)
            is_valid_wedge = False
        else :
            # 趨勢線向後延伸
            for idx in range(pattern_end_date_idx+1,date_to_index(prices,prices.iloc[-1].name)) :
                tmp_resistance_price      = resistance_line_slope * idx + resistance_line_intercept
                tmp_support_price         = support_line_slope * idx + support_line_intercept
                
                resistance_line_end_date  = prices.iloc[idx].name.strftime("%Y-%m-%d")
                resistance_line_end_price = tmp_resistance_price
                support_line_end_date     = resistance_line_end_date
                support_line_end_price    = tmp_support_price
                
                if pattern_name == '上升楔形':
                    if prices.iloc[idx]['Close'] > tmp_resistance_price :
                        # 當為上升楔形時，若收盤價突破壓力時則代表該型態無效
                        pattern_recognition_debug_print('  ╳ 無效的楔形型態！',debug=debug)
                        is_valid_wedge = False
                        break
                    elif prices.iloc[idx]['Close'] < tmp_support_price :
                        # 當為上升楔形時，若收盤價跌破支撐時則代表該型態成立
                        break
                elif pattern_name == '下降楔形':
                    if prices.iloc[idx]['Close'] < tmp_support_price :
                        # 當為下降楔形時，若收盤價跌破支撐時則代表該型態無效
                        pattern_recognition_debug_print('  ╳ 無效的楔形型態！',debug=debug)
                        is_valid_wedge = False
                        break
                    elif prices.iloc[idx]['Close'] > tmp_resistance_price :
                        # 當為下降楔形時，若收盤價突破壓力時則代表該型態成立
                        break
        if is_valid_wedge is True :
            # 建立型態資料
            pattern_data_dict = {'resistance_line_start_date' : resistance_line_start_date , 'resistance_line_end_date' : resistance_line_end_date , \
                                 'resistance_line_start_price' : resistance_line_start_price, 'resistance_line_end_price' : resistance_line_end_price, \
                                 'support_line_start_date' : support_line_start_date, 'support_line_end_date' : support_line_end_date, \
                                 'support_line_start_price' : support_line_start_price , 'support_line_end_price' : support_line_end_price, \
                                 'window':pattern_window}
            pattern_return_dict = {'類型' : '反轉型態', '型態' : pattern_name, '資料' : pattern_data_dict}
    elif pattern_name == '矩形' :
        
        pattern_end_date_idx        = pattern_window.iloc[-1].name
        
        rect_upper_edge_price =  max(pattern_window.iloc[0]['Price'],pattern_window.iloc[2]['Price']) * 1.0
        rect_lower_edge_price =  min(pattern_window.iloc[1]['Price'],pattern_window.iloc[3]['Price']) * 1.0

        resistance_line_start_date = pattern_window.iloc[0]['Date'].strftime("%Y-%m-%d")
        resistance_line_end_date   = pattern_window.iloc[-1]['Date'].strftime("%Y-%m-%d")
        resistance_line_price      = rect_upper_edge_price
        
        support_line_start_date    = resistance_line_start_date
        support_line_end_date      = resistance_line_end_date
        support_line_price         = rect_lower_edge_price
         
        # 趨勢線向後延伸
        for idx in range(pattern_end_date_idx+1,date_to_index(prices,prices.iloc[-1].name)) :
            resistance_line_end_date  = prices.iloc[idx].name.strftime("%Y-%m-%d")
            support_line_end_date     = resistance_line_end_date
            
            if prices.iloc[idx]['Close'] > resistance_line_price or prices.iloc[idx]['Open'] > resistance_line_price or \
              prices.iloc[idx]['Close'] < support_line_price or prices.iloc[idx]['Open'] < support_line_price :
                break
        # 建立型態資料
        pattern_data_dict = {'resistance_line_start_date' : resistance_line_start_date , 'resistance_line_end_date' : resistance_line_end_date , \
                             'resistance_line_price' : resistance_line_price, \
                             'support_line_start_date' : support_line_start_date, 'support_line_end_date' : support_line_end_date, \
                             'support_line_price' : support_line_price, \
                             'window':pattern_window}
        pattern_return_dict = {'類型' : '盤整型態', '型態' : pattern_name, '資料' : pattern_data_dict}
    elif pattern_name == '上升旗形' or pattern_name == '下降旗形' or pattern_name == '看跌三角旗形' or pattern_name == '看漲三角旗形'  : 
        
        pattern_end_date_idx        = pattern_window.iloc[-1].name
        
        if pattern_name == '上升旗形' or pattern_name == '看跌三角旗形':
            resistance_line_index   = [2,4]
            support_line_idx        = [1,3]
        else :
            resistance_line_index   = [1,3]
            support_line_idx        = [2,4]
        
        resistance_line_start_date  = pattern_window.iloc[1]['Date'].strftime("%Y-%m-%d")
        resistance_line_end_date    = pattern_window.iloc[-1]['Date'].strftime("%Y-%m-%d")
        resistance_line_x           = [date_to_index(prices,pattern_window.iloc[resistance_line_index[0]]['Date']),date_to_index(prices,pattern_window.iloc[resistance_line_index[1]]['Date'])]
        resistance_line_y           = [pattern_window.iloc[resistance_line_index[0]]['Price'],pattern_window.iloc[resistance_line_index[1]]['Price']]
        resistance_line_slope,resistance_line_intercept = np.polyfit(resistance_line_x,resistance_line_y,1)
        resistance_line_start_price = resistance_line_slope * date_to_index(prices,resistance_line_start_date) + resistance_line_intercept
        resistance_line_end_price   = resistance_line_slope * date_to_index(prices,resistance_line_end_date) + resistance_line_intercept
                
        support_line_start_date     = resistance_line_start_date
        support_line_end_date       = resistance_line_end_date
        support_line_x              = [date_to_index(prices,pattern_window.iloc[support_line_idx[0]]['Date']),date_to_index(prices,pattern_window.iloc[support_line_idx[1]]['Date'])]
        support_line_y              = [pattern_window.iloc[support_line_idx[0]]['Price'],pattern_window.iloc[support_line_idx[1]]['Price']]
        support_line_slope,support_line_intercept = np.polyfit(support_line_x,support_line_y,1)
        support_line_start_price    = support_line_slope * date_to_index(prices,support_line_start_date) + support_line_intercept
        support_line_end_price      = support_line_slope * date_to_index(prices,support_line_end_date) + support_line_intercept
        
        is_valid_flag = True
        # 趨勢線向後延伸
        for idx in range(pattern_end_date_idx+1,date_to_index(prices,prices.iloc[-1].name)) :
            tmp_resistance_price      = resistance_line_slope * idx + resistance_line_intercept
            tmp_support_price         = support_line_slope * idx + support_line_intercept
            
            resistance_line_end_date  = prices.iloc[idx].name.strftime("%Y-%m-%d")
            resistance_line_end_price = tmp_resistance_price
            support_line_end_date     = resistance_line_end_date
            support_line_end_price    = tmp_support_price
            
            if pattern_name == '上升旗形' or pattern_name == '看跌三角旗形':
                if prices.iloc[idx]['Close'] > tmp_resistance_price :
                    # 當為上升旗形(看跌)或看跌三角旗形時，若收盤價突破壓力時則代表該型態無效
                    pattern_recognition_debug_print('  ╳ 無效的旗形型態！',debug=debug)
                    is_valid_flag = False
                    break
                elif prices.iloc[idx]['Close'] < tmp_support_price :
                    # 當為上升旗形(看跌)或看跌三角旗形時，若收盤價跌破支撐時則代表該型態成立
                    break
            elif pattern_name == '下降旗形' or pattern_name == '看漲三角旗形':
                if prices.iloc[idx]['Close'] < tmp_support_price :
                    # 當為下降旗形(看漲)或看漲三角旗形時，若收盤價跌破支撐時則代表該型態無效
                    pattern_recognition_debug_print('  ╳ 無效的旗形型態！',debug=debug)
                    is_valid_flag = False
                    break
                elif prices.iloc[idx]['Close'] > tmp_resistance_price :
                    # 當為下降旗形(看漲)或看漲三角旗形時，若收盤價突破壓力時則代表該型態成立
                    break
        if is_valid_flag is True :
            # 建立型態資料
            pattern_data_dict = {'resistance_line_start_date' : resistance_line_start_date , 'resistance_line_end_date' : resistance_line_end_date , \
                                 'resistance_line_start_price' : resistance_line_start_price, 'resistance_line_end_price' : resistance_line_end_price, \
                                 'support_line_start_date' : support_line_start_date, 'support_line_end_date' : support_line_end_date, \
                                 'support_line_start_price' : support_line_start_price , 'support_line_end_price' : support_line_end_price, \
                                 'window':pattern_window}
            pattern_return_dict = {'類型' : '中繼型態', '型態' : pattern_name, '資料' : pattern_data_dict}
    else :
        pass
        
    return pattern_return_dict

##### 【內部函式】 型態識別整合 #####
def chart_pattern_recognition( prices, debug=False):
    # 型態回傳列表
    pattern_return_list = []
    
    # 建立「股票技術型態識別」物件
    chart_pattern = StockChartPatterns( prices, debug=debug)
    
    # 識別：底型反轉操作法之底部型態
    bottom_pattern_exist        = False
    bottom_pattern_reached      = False
    bottom_pattern_reached_date = None
    turning_point_args          = []
    # 轉折點參數：端點類型 ＝ open_close ，週期 ＝ 短 (order = 5)
    turning_point_args.append({'mode':'open_close', 'order':5})
    # 轉折點參數：端點類型 ＝ open_close ，週期 ＝ 中 (order = 10)
    turning_point_args.append({'mode':'open_close', 'order':10})
    # 轉折點參數：端點類型 ＝ close ，週期 ＝ 中 (order = 10)
    turning_point_args.append({'mode':'close', 'order':10, 'smoothing':3})
    patterns                    = chart_pattern.RecognitionBottom(turning_point_args=turning_point_args)
    possible_bottom_pattern     = None
    possible_bottom_end_idx     = date_to_index(prices,prices.iloc[0].name)
    for pattern in patterns :
        bottom_pattern = patterns[-1]['bottom_pattern']
        bottom_end_idx = date_to_index(prices,bottom_pattern['neckline_end_date'])
        if bottom_end_idx > possible_bottom_end_idx :
            possible_bottom_pattern = bottom_pattern
            possible_bottom_end_idx = bottom_end_idx
    if possible_bottom_pattern is not None :
        if date_to_index(prices,possible_bottom_pattern['neckline_end_date']) > (date_to_index(prices,prices.iloc[-1].name) - 60) :
            # 底部型態識別之後處理程序
            bottom_pattern_exist = True
            if 'bottom_pattern_breakout_date' in possible_bottom_pattern :
                # 底部型態突破後確認與處理
                for idx in range(date_to_index(prices,possible_bottom_pattern['bottom_pattern_breakout_date']),date_to_index(prices,prices.iloc[-1].name)+1) :
                    # 當最高價大於等於底部型態目標價時，視為底部型態完成（到達滿足區或目標價）
                    if prices.iloc[idx]['High'] >= possible_bottom_pattern['target_price'] :
                        bottom_pattern_reached      = True
                        bottom_pattern_reached_date = prices.iloc[idx].name.strftime("%Y-%m-%d")
                        pattern_recognition_debug_print('★ 已達底部型態之目標價 ： 日期 ＝ {} （索引 ＝ {}）'.format(bottom_pattern_reached_date,idx),debug=debug)
                        break
                    # 當收盤價小於突破價格５％時，該底部型態可能是突破失敗的情況
                    if prices.iloc[idx]['Close'] < (possible_bottom_pattern['bottom_pattern_breakout_price'] - (possible_bottom_pattern['bottom_pattern_breakout_price'] * 0.05)):
                        bottom_pattern_exist = False
                        pattern_recognition_debug_print('☆ 底部型態可能突破失敗：突破價格為{:.2f}， 跌破日{}之收盤價為{:.2f}）'.format(possible_bottom_pattern['bottom_pattern_breakout_price'],prices.iloc[idx].name.strftime("%Y-%m-%d"),prices.iloc[idx]['Close']),debug=debug)
                        break
            else :
                # 底部型態尚未突破，因此不做進一步確認與處理
                pass
        else :
            pattern_recognition_debug_print('◆ 找到的底部型態太靠前 ： 頸線結束日期 ＝ {} （索引 ＝ {}）， 價格資料的最後一個索引 ＝ {} '.format(possible_bottom_pattern['neckline_end_date'],date_to_index(prices,possible_bottom_pattern['neckline_end_date']),date_to_index(prices,prices.iloc[-1].name)),debug=debug)
    
    # 由轉折點識別型態
    turning_point_args = []
    # 轉折點參數：端點類型 ＝ high_low ，週期 ＝ 短 (order = 5) （TradingView圖表形態標準定義）
    turning_point_args.append({'mode':'high_low', 'order':5})
    # 轉折點參數：端點類型 ＝ open_close ，週期 ＝ 短 (order = 5)
    turning_point_args.append({'mode':'open_close', 'order':5})
    # 轉折點參數：端點類型 ＝ close ，週期 ＝ 中 (order = 10)
    turning_point_args.append({'mode':'close', 'order':10, 'smoothing':3})
    # 轉折點參數：端點類型 ＝ close ，週期 ＝ 中 (order = 10)
    turning_point_args.append({'mode':'close', 'order':10, 'smoothing':5})
    # 轉折點參數：端點類型 ＝ open_close ，週期 ＝ 中 (order = 10)
    turning_point_args.append({'mode':'open_close', 'order':10})
    # 轉折點參數：端點類型 ＝ open_close ，週期 ＝ 中 (order = 20)
    turning_point_args.append({'mode':'open_close', 'order':20})
    patterns               = chart_pattern.Recognition(max_bars=360, turning_point_args=turning_point_args)
    possible_patterns_list = []
    if patterns is not None and len(patterns) > 0 :
        for pattern_name in patterns:
            if bottom_pattern_exist is True and bottom_pattern_reached is False and ('底' in pattern_name or pattern_name == '下降楔形') :
                # 當有未到目標價的底部型態或底部型態雛形時，（由轉折點所識別之）底部或下降楔形型態將會被排除
                continue
            for pattern in patterns[pattern_name] :
                cureent_pattern_first_idx  = date_to_index(prices,pattern['window'].iloc[0]['Date'])
                current_pattern_last_idx   = date_to_index(prices,pattern['window'].iloc[-1]['Date'])
                price_first_idx            = date_to_index(prices,prices.iloc[0].name)
                price_last_idx             = date_to_index(prices,prices.iloc[-1].name)
                if bottom_pattern_exist is True :
                    # 當已識別到（底型反轉操作法之）底部型態後所需額外處理程序
                    if bottom_pattern_reached is True :
                        price_first_idx = date_to_index(prices,bottom_pattern_reached_date)
                        if cureent_pattern_first_idx < price_first_idx :
                            # 底部型態完成（到目標價或滿足區）後，將會排除在其之前的（由轉折點所識別之）型態
                            #pattern_recognition_debug_print('底部型態完成後被排除的型態：{}\n{}'.format(pattern_name,pattern),debug=debug)
                            continue
                    else :
                        price_last_idx  = date_to_index(prices,possible_bottom_pattern['neckline_start_date'])
                        if current_pattern_last_idx > price_last_idx :
                            # 當有未到目標價的底部型態或底部型態雛形時，將會排除在其之後的（由轉折點所識別之）型態
                            #pattern_recognition_debug_print('底部型態或雛形時被排除的型態：{}\n{}'.format(pattern_name,pattern),debug=debug)
                            continue
                if len(possible_patterns_list) == 0:
                    possible_pattern = [pattern_name,pattern['argument'],pattern['window']]
                    possible_patterns_list.append(possible_pattern)
                else :
                    possible_pattern_last_idx  = date_to_index(prices,possible_pattern[2].iloc[-1]['Date'])
                    if (price_last_idx - current_pattern_last_idx) < (price_last_idx - possible_pattern_last_idx) :
                        possible_pattern = [pattern_name,pattern['argument'],pattern['window']]
                        # 添加於列表頭部
                        possible_patterns_list.insert(0, possible_pattern)
        pattern_recognition_debug_print('由轉折點識別之可能型態列表 ： \n{}'.format(possible_patterns_list),debug=debug)
    # 處理識別結果
    if len(possible_patterns_list) != 0 :
        for possible_pattern in possible_patterns_list :
            pattern_name     = possible_pattern[0]
            pattern_window   = possible_pattern[2]
            result           = pattern_post_processing( prices, pattern_name, pattern_window, debug=debug)
            pattern          = None
            pattern_end_idx  = None
            if result is not None :
                pattern = result['資料']
                if 'neckline_end_date' in pattern :
                    pattern_end_idx = date_to_index(prices,pattern['neckline_end_date'])
                elif 'support_line_end_date' in pattern :
                    pattern_end_idx = date_to_index(prices,pattern['support_line_end_date'])
                if pattern_end_idx is not None and pattern_end_idx > (date_to_index(prices,prices.iloc[-1].name) - 60) :
                    pattern_return_list.append(result)
                    break
                else :
                    pattern_recognition_debug_print('◇ 從轉折點找到的型態太靠前 ： 頸線／趨勢線結束日期 ＝ {} （索引 ＝ {}）， 價格資料的最後一個索引 ＝ {} '.format(prices.iloc[pattern_end_idx].name.strftime('%Y-%m-%d'),pattern_end_idx,price_last_idx),debug=debug)
    
    if bottom_pattern_exist is True and possible_bottom_pattern is not None :
        pattern_return_list.append({'類型' : '底型反轉', '型態' : '底部型態', '資料' : possible_bottom_pattern, '已達目標價之日期' : bottom_pattern_reached_date })
    
    return pattern_return_list

###### 【內部函式】 產生底部型態K線圖的圖像 #####
def generate_bottom_pattern_image( prices, recognition_patterns):
    seq_of_seq_of_points = []
    alines_linewidths    = []
    range_prices         = None
    image                = None
    
    for recognition_pattern in recognition_patterns :
        pattern_type = recognition_pattern['類型']
        pattern_name = recognition_pattern['型態']
        pattern      = recognition_pattern['資料']
        
        if pattern_type == '底型反轉' :
            
            # 讀取底部型態資訊
            bottom_pattern          = pattern
            previous_high_date      = bottom_pattern['previous_high_date']
            bottom_pattern_breakout = False
            if 'bottom_pattern_breakout_date' in bottom_pattern :
                bottom_pattern_breakout_date  = bottom_pattern['bottom_pattern_breakout_date']
                bottom_pattern_breakout_price = bottom_pattern['bottom_pattern_breakout_price']
                bottom_pattern_breakout = True
            neckline_start_date     = bottom_pattern['neckline_start_date']
            neckline_start_price    = bottom_pattern['neckline_start_price']
            neckline_end_date       = bottom_pattern['neckline_end_date']
            neckline_end_price      = bottom_pattern['neckline_end_price']
            bottom_price_date       = bottom_pattern['bottom_price_date']
            bottom_price            = bottom_pattern['bottom_price']
            on_neckline_price       = bottom_pattern['on_neckline_price']
            target_price            = bottom_pattern['target_price']
            
            # 設定頸線
            if bottom_pattern_breakout is True :
                seq_of_seq_of_points.append([(neckline_start_date,neckline_start_price),(neckline_end_date,neckline_end_price)])
                alines_linewidths.append(1.2)
                seq_of_seq_of_points.append([(bottom_price_date,bottom_price),(bottom_price_date,on_neckline_price)])
                alines_linewidths.append(10)
                seq_of_seq_of_points.append([(bottom_pattern_breakout_date,bottom_pattern_breakout_price),(bottom_pattern_breakout_date,target_price)])
                alines_linewidths.append(10)
            else :
                seq_of_seq_of_points.append([(neckline_start_date,neckline_start_price),(neckline_end_date,neckline_end_price)])
                alines_linewidths.append(1.2)
                seq_of_seq_of_points.append([(bottom_price_date,bottom_price),(bottom_price_date,on_neckline_price)])
                alines_linewidths.append(10)
                seq_of_seq_of_points.append([(neckline_end_date,neckline_end_price),(neckline_end_date,target_price)])
                alines_linewidths.append(10)
            
            # 設定圖像區間
            range_prices = prices[previous_high_date:]
            
            break
    
    if range_prices is not None and seq_of_seq_of_points != [] and alines_linewidths != [] :
        # 設定K線格式
        mc = mpf.make_marketcolors(up='xkcd:light red', down='xkcd:almost black', inherit=True)
        # TODO : 由於make_marketcolors方法欠缺vcedge參數，因此手動修正mc色彩
        mc['vcedge'] = {'up': 'xkcd:light red', 'down': 'xkcd:almost black'}
        s  = mpf.make_mpf_style(base_mpf_style='yahoo', marketcolors=mc)
        # 設定參數
        img = io.BytesIO()
        kwargs = dict(type='candle', style=s, figratio=(19,10), volume=True, alines=dict(alines=seq_of_seq_of_points, linewidths=tuple(alines_linewidths), colors='xkcd:orange yellow', alpha=0.6), datetime_format='%Y-%m-%d', savefig=dict(fname=img,format='png'))
        # 繪製K線圖
        mpf.plot(range_prices,**kwargs)
        # 刪除空白
        image    = Image.open(img).convert("RGB")
        image    = crop_borders(image, crop_color=(255, 255, 255))
        crop_img = io.BytesIO()
        image.save(crop_img,format='PNG')
    
    return image

###### 【內部函式】 來源 ： https://hackmd.io/@tai-quantup/ch5 #####
# 黃金交叉
def crossover(over,down):
    a1 = over
    b1 = down
    a2 = a1.shift(1)
    b2 = b1.shift(1)
    crossover =  (a1>a2) & (a1>b1) & (b2>a2)
    return crossover
# 死亡交叉
def crossunder(down,over):
    a1 = down
    b1 = over
    a2 = a1.shift(1)
    b2 = b1.shift(1)
    crossdown =  (a1<a2) & (a1<b1) & (b2<a2)
    return crossdown
    
###### 【內部函式】 當日Ｋ價格資料為零時之修正函式 ######
# 參考 ： https://finmind.github.io/tutor/TaiwanMarket/Technical/#taiwanstockprice 
def correcting_zero_price_issue( daily_price_df, debug = False) :
    # 開啟寫時複製(Copy-on-Write)
    copy_on_write = pd.options.mode.copy_on_write
    pd.options.mode.copy_on_write = True
    
    # 找出開盤價、最高價、收盤價與最低價皆為0的價格資料
    zero_prices_df =  daily_price_df[(daily_price_df['Open'] == 0.0) & (daily_price_df['High'] == 0.0) & (daily_price_df['Low'] == 0.0) & (daily_price_df['Close'] == 0.0)]
    if zero_prices_df.empty is False :
        zero_prices_idx = zero_prices_df.index
        df_first_idx    = daily_price_df.iloc[0].name
        for idx in zero_prices_idx :
            if (idx - 1) >= df_first_idx :
                # 當開盤價、最高價、收盤價與最低價皆為0時，會用前一個交易日的收盤價來做修正
                prev_close_price = daily_price_df.loc[idx-1]['Close']
                prev_stock_id    = daily_price_df.loc[idx-1]['StockID']
                curr_stock_id    = daily_price_df.loc[idx]['StockID']
                if debug is True :
                    print('ＤＥＢＵＧ ： 〈代碼：{}，日期：{}〉  修改前：開 ＝ {} 高 ＝ {} 低 ＝ {} 收 ＝ {}'.format(curr_stock_id,daily_price_df.loc[idx]['Date'],daily_price_df.loc[idx,'Open'],daily_price_df.loc[idx,'High'],daily_price_df.loc[idx,'Low'],daily_price_df.loc[idx,'Close']), end='')
                daily_price_df.loc[idx,'Open']  = prev_close_price
                daily_price_df.loc[idx,'High']  = prev_close_price
                daily_price_df.loc[idx,'Low']   = prev_close_price
                daily_price_df.loc[idx,'Close'] = prev_close_price
                if debug is True :
                    print(' ， 修改後：開 ＝ {} 高 ＝ {} 低 ＝ {} 收 ＝ {}'.format(daily_price_df.loc[idx,'Open'],daily_price_df.loc[idx,'High'],daily_price_df.loc[idx,'Low'],daily_price_df.loc[idx,'Close']))
            else :
                pass
    
    # 還原初始狀態
    pd.options.mode.copy_on_write = copy_on_write
    
#####  【內部函式】 整體評價 — 給ＧＰＴ模型參照用的均線候選資格預先處理函式 ####
# TODO : 因應一些問題修改而新增的函式，持續確認中
def get_ma_candidates(ref_price_sma_json):
    data = json.loads(ref_price_sma_json)
    dates = sorted(data["Close"].keys())

    if len(dates) < 2:
        raise ValueError("至少需要兩個交易日的資料")

    latest_date = dates[-1]
    previous_date = dates[-2]

    close = float(data["Close"][latest_date])

    if not math.isfinite(close):
        raise ValueError("最新收盤價無效")

    result = {
        "最新收盤價": close,
        "支撐候選均線": {},
        "壓力候選均線": {},
        "排除均線": []
    }

    for period in (5, 10, 20, 60):
        key = f"SMA{period}"
        name = f"{period}日線"

        try:
            current = float(data[key][latest_date])
            previous = float(data[key][previous_date])
        except (KeyError, TypeError, ValueError):
            result["排除均線"].append(name)
            continue

        if not all(math.isfinite(v) for v in (current, previous)):
            result["排除均線"].append(name)
            continue

        if current < close and current > previous:
            result["支撐候選均線"][name] = current
        elif current > close and current < previous:
            result["壓力候選均線"][name] = current
        else:
            result["排除均線"].append(name)

    return json.dumps(result, ensure_ascii=False, separators=(",", ":"))

    
##### 股票解盤 #####
class StockAnalysis :
    
    ### StockAnalysis類別的建構子 ###
    def __init__( self, sqlite_db_path = 'data/stock.db', debug = False) :
        # 設定除錯旗標
        self._debug = debug
        # 連線資料庫
        if os.path.isfile(sqlite_db_path):
            self._conn = sqlite3.connect( sqlite_db_path)
        else :
            raise ValueError('The database file does not exist.')
        # 從資料庫中載入「台股總覽 TaiwanStockInfo」
        try :
            self._df_stock_info = pd.read_sql("SELECT * FROM StockInfo", self._conn)
        except Exception as e:
            raise ValueError('An error occurred while loading TaiwanStockInfo.')
        # 建立OpenAI API物件
        # 參照 ： https://pypi.org/project/openai/
        load_dotenv(find_dotenv())
        api_key = os.environ.get('OPENAI_API_KEY_TOKEN')
        try :
            self._openai_api_client = OpenAI(api_key = api_key)
        except Exception as e:
            raise ValueError('Failed to create OpenAI object.')
        # 定義內部屬性
        self._reset_internal_attribute()
    
    ### 個股篩選程序 ###
    def screener( self) :
        # 從資料庫中載入「台股總覽 TaiwanStockInfo」
        df_stock_info = pd.read_sql("SELECT * FROM StockInfo", self._conn)

        stock_id_list1 = []
        # 篩選一 : 保留加權與櫃買個股，並排除ETF、ETN、指數、大盤、所有證券與受益證券...等類別之股票
        #  ※ 追加排除：有英文字的股票
        for idx,stock_info in df_stock_info.iterrows() :
            stock_info_id = stock_info['StockID']
            stock_info_type = stock_info['Type']
            stock_info_category = stock_info['IndustryCategory']
            if stock_info_type == 'tpex' or stock_info_type == 'twse' :
                if 'ETF' not in stock_info_category and 'ETN' not in stock_info_category and \
                  stock_info_category != 'Index' and stock_info_category != '大盤' and\
                  stock_info_category != '所有證券' and stock_info_category != '受益證券' and\
                  stock_info_id.isdigit() is True:
                    stock_id_list1.append(stock_info_id)
        
        # 設定開始日期與結束日期
        current_date      = datetime.datetime.today()
        daily_end_date    = current_date.strftime('%Y-%m-%d')
        daily_start_date  = current_date - datetime.timedelta(days=240)
        daily_start_date  = daily_start_date.strftime('%Y-%m-%d')
        
        # 讀取日Ｋ價格資料
        sql_cmd = "SELECT * FROM DailyPrice WHERE Date BETWEEN '{}' AND '{}' ORDER BY Date".format(daily_start_date,daily_end_date)
        daily_price_df = pd.read_sql( sql_cmd, self._conn)
        
        stock_id_list2 = []
        # 篩選二 : 保留股價落在10元至100元間的個股
        #  ※ 追加條件：當日成交量大於500張
        for stock_id in stock_id_list1 :
            df_prices = daily_price_df.loc[daily_price_df['StockID'] == stock_id]
            if df_prices.empty is False :
                
                # 成交量格式轉換
                df_prices           = df_prices.drop(columns=['Value'])
                df_prices['Volume'] = df_prices['Volume'].div(1000)
                df_prices['Volume'] = df_prices['Volume'].round()
                
                last_close_price = df_prices.iloc[-1]['Close']
                last_volume      = df_prices.iloc[-1]['Volume']
                if last_close_price > 10.00 and last_close_price < 100.0 and last_volume > 500 :
                    stock_id_list2.append(stock_id)
        
        # 篩選三 : ADX指標上升穿越20且+DI > -DI
        stock_id_list3 = []
        for stock_id in stock_id_list2 :
            df_prices = daily_price_df.loc[daily_price_df['StockID'] == stock_id]
            # 日期格式轉換
            df_prices           = df_prices.drop(columns=['SerialNo','StockID'])
            df_prices['Date']   = df_prices['Date'].astype('datetime64[ns]')
            df_prices.set_index(df_prices['Date'],inplace=True)
            df_prices           = df_prices.drop(columns=['Date'])

            # 成交量格式轉換
            df_prices           = df_prices.drop(columns=['Value'])
            df_prices['Volume'] = df_prices['Volume'].div(1000)
            df_prices['Volume'] = df_prices['Volume'].round()
            
            # 日Ｋ價格資料轉換為talib格式
            df_prices_talib          = df_prices.copy()
            df_prices_talib.columns  = [ i.lower() for i in df_prices_talib.columns]
            
            # 計算ADX指標
            talib_adx = ADX( df_prices_talib, timeperiod=14)
            if talib_adx.iloc[-1] > 20 and talib_adx.iloc[-2] < 20 :
                # 計算+DI與-DI指標
                talib_plus_di = PLUS_DI( df_prices_talib, timeperiod=14)
                talib_minus_di = MINUS_DI( df_prices_talib, timeperiod=14)
                if talib_plus_di.iloc[-1] > talib_minus_di.iloc[-1] :
                    stock_id_list3.append(stock_id)
        
        # 篩選結果
        result_list = []
        for stock_id in stock_id_list3 :
            stock_info = df_stock_info.loc[df_stock_info['StockID'] == stock_id]
            result_list.append((stock_info.iloc[0]['StockID'],stock_info.iloc[0]['StockName']))
        
        return result_list
    
    ### 解盤程序 ###
    def analysis( self, stock_id) :
        
        # 技術分析工具列表
        tool_list = []
        
        # 解盤內容
        description_list = []
        
        # 重置內部屬性
        self._reset_internal_attribute()
        
        # 從資料庫中載入價格資料
        result = self._loading_price_data(stock_id)
        if result is False :
            # TODO : 持續驗證中
            return None,None
        
        # 技術指標計算
        self._technical_indicators()
        
        # （１） Ｋ線／Ｋ棒
        description = self._k_line_pattern_recogntion()
        tool_list.append('Ｋ線／Ｋ棒')
        description_list.append(description)
        
        # （２） Ｋ線圖
        description = self._rank_evaluate()
        tool_list.append('Ｋ線圖')
        description_list.append(description)
        
        # （３） 成交量
        description = self._price_volume_relationship()
        tool_list.append('成交量')
        description_list.append(description)
        
        # （４） 型態
        description, bottom_pattern_image = self._pattern_recognition()
        tool_list.append('型態')
        description_list.append(description)
        if bottom_pattern_image is not None :
            self._image_dict['底部型態'] = bottom_pattern_image
        
        # （５） 移動平均線
        description = self._moving_average_trend()
        tool_list.append('移動平均線')
        description_list.append(description)
        
        # （６） ＫＤ指標
        description = self._kd_cross()
        tool_list.append('ＫＤ指標')
        description_list.append(description)
        
        # （７） ＭＡＣＤ指標
        description = self._macd_long_short()
        tool_list.append('ＭＡＣＤ指標')
        description_list.append(description)
        
        # （８） 週Ｋ－週ＫＤ指標
        description = self._weekly_kd_cross()
        tool_list.append('週Ｋ－週ＫＤ指標')
        description_list.append(description)
        
        # 整體評價
        overall_evaluation_image,overall_evaluation_result = self._overall_evaluation()
        tool_list.append('整體評價')
        description_list.append(overall_evaluation_result)
        self._image_dict['整體評價'] = overall_evaluation_image
        
        # 解盤內容輸出
        df_result         = pd.DataFrame([tool_list, description_list])
        df_result         = df_result.transpose()
        df_result.columns = ['技術分析工具', '解盤內容']
        df_result.set_index(df_result['技術分析工具'],inplace=True)
        df_result         = df_result.drop(columns=['技術分析工具'])
        
        # 輸出：解盤內容(DataFrame),底部型態影像(dict)
        return df_result,self._image_dict
        
    ### 列印除錯訊息之內部方法 ###
    def _debug_print( self, msg) :
        if self._debug is True :
            print("ＤＥＢＵＧ ： {}".format(msg))
    
    ### 重置內部屬性之內部方法 ###
    def _reset_internal_attribute( self) :
        self._stock_id              = None
        self._daily_price_df        = None
        self._daily_price_df_len    = None
        self._weekly_price_df       = None
        self._daily_price_talib_df  = None
        self._sma_df                = None
        self._kd_df                 = None
        self._macd_df               = None
        self._weekly_kd_df          = None
        self._price_volume_unit_str = None
        self._price_unit            = None
        self._volume_unit           = None
        self._image_dict            = {}
    
    ### 從資料庫中載入日Ｋ與週Ｋ資料之內部方法 ###
    def _loading_price_data( self, stock_id) :
        
        # 將載入的「台股總覽 TaiwanStockInfo」進行格式轉換
        df_stock_info = self._df_stock_info.set_index(self._df_stock_info['StockID'],inplace=False)
        df_stock_info = df_stock_info.drop(columns=['StockID'])
        
        # 判斷股票代碼(stock_id)是否存在於「台股總覽 TaiwanStockInfo」中
        if stock_id in df_stock_info.index:
            
            # 取得該股票代碼的產業分類
            individual_stock_info = df_stock_info.loc[stock_id]
            industry_category     = individual_stock_info['IndustryCategory']
            
            # 設定開始日期與結束日期
            current_date       = datetime.datetime.today()
            daily_end_date     = current_date.strftime('%Y-%m-%d')
            daily_start_date,_ = get_monday_to_sunday((current_date - datetime.timedelta(days=730)).strftime('%Y-%m-%d'))
            weekly_start_date  = daily_start_date
            weekly_end_date,_  = get_monday_to_sunday(daily_end_date)
            sqlcmd             = "SELECT * FROM WeeklyPrice WHERE StockID='{}' AND Date='{}'".format(stock_id,weekly_end_date)
            df                 = pd.read_sql_query(sqlcmd, self._conn)
            if df.empty is True :
                weekly_end_date,_ = get_monday_to_sunday(daily_end_date,weekly=-1)
            self._debug_print('日Ｋ開始日期 ＝ {} ，日Ｋ結束日期 ＝ {} ， 週Ｋ開始日期 ＝ {} ， 週Ｋ結束日期 ＝ {}'.format(daily_start_date,daily_end_date,weekly_start_date,weekly_end_date))
            
            # 讀取日Ｋ價格資料
            sql_cmd = "SELECT * FROM DailyPrice WHERE StockID='{}' AND (Date BETWEEN '{}' AND '{}') ORDER BY Date".format(stock_id,daily_start_date,daily_end_date)
            try :
                daily_price_df = pd.read_sql( sql_cmd, self._conn)
            except Exception as e:
                self._debug_print('讀取日Ｋ資料錯誤，錯誤訊息＝ {}'.format(str(e)))
                return False
                
            # TODO : 持續驗證中
            if daily_price_df.empty :
                self._debug_print('錯誤：日Ｋ資料為空')
                return False
                
            # 調整停牌或未交易之日Ｋ價格資料
            correcting_zero_price_issue( daily_price_df, debug = self._debug)
            # 格式轉換：日期格式、成交量(成交值)
            daily_price_df           = daily_price_df.drop(columns=['SerialNo','StockID'])
            daily_price_df['Date']   = daily_price_df['Date'].astype('datetime64[ns]')
            daily_price_df.set_index(daily_price_df['Date'],inplace=True)
            daily_price_df           = daily_price_df.drop(columns=['Date'])
            if industry_category == 'Index' or industry_category == '大盤' :
                daily_price_df           = daily_price_df.drop(columns=['Volume'])
                daily_price_df           = daily_price_df.rename(columns={'Value':'Volume'})
                daily_price_df['Volume'] = daily_price_df['Volume'].div(100000000.00)
                daily_price_df['Volume'] = daily_price_df['Volume'].round(2)
            else :
                daily_price_df           = daily_price_df.drop(columns=['Value'])
                daily_price_df['Volume'] = daily_price_df['Volume'].div(1000)
                daily_price_df['Volume'] = daily_price_df['Volume'].round()
                daily_price_df['Volume'] = daily_price_df['Volume'].astype('int64')
            self._daily_price_df         = daily_price_df
            self._daily_price_df_len     = len(self._daily_price_df)
            self._debug_print('日Ｋ價格資料總數＝ {}'.format(self._daily_price_df_len))
            
            # 讀取週Ｋ價格資料
            sql_cmd = "SELECT * FROM WeeklyPrice WHERE StockID='{}' AND (Date BETWEEN '{}' AND '{}') ORDER BY Date".format(stock_id,weekly_start_date,weekly_end_date)
            try :
                weekly_price_df = pd.read_sql( sql_cmd, self._conn)
            except Exception as e:
                self._debug_print('讀取週Ｋ資料錯誤，錯誤訊息＝ {}'.format(str(e)))
                return False
            
            # TODO : 持續驗證中
            if weekly_price_df.empty :
                self._debug_print('錯誤：週Ｋ資料為空')
                return False
            
            # 格式轉換：日期格式、成交量(成交值)
            weekly_price_df           = weekly_price_df.drop(columns=['SerialNo','StockID'])
            weekly_price_df['Date']   = weekly_price_df['Date'].astype('datetime64[ns]')
            weekly_price_df.set_index(weekly_price_df['Date'],inplace=True)
            weekly_price_df           = weekly_price_df.drop(columns=['Date'])
            if industry_category == 'Index' or industry_category == '大盤' :
                weekly_price_df           = weekly_price_df.drop(columns=['Volume'])
                weekly_price_df           = weekly_price_df.rename(columns={'Value':'Volume'})
                weekly_price_df['Volume'] = weekly_price_df['Volume'].div(100000000.00)
                weekly_price_df['Volume'] = weekly_price_df['Volume'].round(2)
            else :
                weekly_price_df           = weekly_price_df.drop(columns=['Value'])
                weekly_price_df['Volume'] = weekly_price_df['Volume'].div(1000)
                weekly_price_df['Volume'] = weekly_price_df['Volume'].round()
                weekly_price_df['Volume'] = weekly_price_df['Volume'].astype('int64')
            self._weekly_price_df         = weekly_price_df
            
            if industry_category == 'Index' or industry_category == '大盤' :
                self._price_volume_unit_str = '價格單位為點，成交量單位為億元'
                self._price_unit            = '點'
                self._volume_unit           = '億元'
            else :
                self._price_volume_unit_str = '價格單位為元，成交量單位為張'
                self._price_unit            = '元'
                self._volume_unit           = '張'
            
            # 保存股票代碼
            self._stock_id = stock_id
            
            return True
        return False
    
    ### 使用talib程式庫計算技術指標之內部方法 ###
    def _technical_indicators( self) :
        # 日Ｋ價格資料轉換為talib格式
        daily_price_df_talib          = self._daily_price_df.copy()
        daily_price_df_talib.columns  = [ i.lower() for i in daily_price_df_talib.columns]
        self._daily_price_talib_df    = daily_price_df_talib
        
        # 週Ｋ價格資料轉換為talib格式
        weekly_price_df_talib         = self._weekly_price_df.copy()
        weekly_price_df_talib.columns = [ i.lower() for i in weekly_price_df_talib.columns]
        
        # 計算移動平均線
        talib_sma5        = SMA( daily_price_df_talib, timeperiod=5)
        talib_sma10       = SMA( daily_price_df_talib, timeperiod=10)
        talib_sma20       = SMA( daily_price_df_talib, timeperiod=20)
        talib_sma60       = SMA( daily_price_df_talib, timeperiod=60)
        talib_sma120      = SMA( daily_price_df_talib, timeperiod=120)
        talib_sma240      = SMA( daily_price_df_talib, timeperiod=240)
        # 設定名稱
        talib_sma5.name   = 'SMA5'
        talib_sma10.name  = 'SMA10'
        talib_sma20.name  = 'SMA20'
        talib_sma60.name  = 'SMA60'
        talib_sma120.name = 'SMA120'
        talib_sma240.name = 'SMA240'
        # 合併各條均線
        talib_sma_df      = pd.concat([talib_sma5, talib_sma10, talib_sma20, talib_sma60, talib_sma120, talib_sma240], axis=1)
        # 取小數點後兩位
        self._sma_df      = talib_sma_df.round(2)
        
        # 計算ＫＤ指標
        talib_daily_kd = STOCH( daily_price_df_talib, fastk_period=9, slowk_period=3, slowd_period=3)
        # 取小數點後兩位
        self._kd_df    = talib_daily_kd.round(2)
        
        # 計算ＭＡＣＤ指標
        talib_daily_macd = MACD( daily_price_df_talib, fastperiod=12, slowperiod=26, signalperiod=9)
        # 取小數點後兩位
        self._macd_df    = talib_daily_macd.round(2)
        
        # 計算週ＫＤ指標
        talib_weekly_kd    = STOCH( weekly_price_df_talib, fastk_period=6, slowk_period=3, slowd_period=3)
        # 取小數點後兩位
        self._weekly_kd_df = talib_weekly_kd.round(2)
        
    ### 量化技術分析工具： Ｋ線型態識別 ###
    def _k_line_pattern_recogntion( self) :
        # 當價格資料筆數不足時之處理程序
        # TODO : 持續驗證中
        if self._daily_price_df_len < 5 :
            description_str = '（價格資料筆數不足）'
            return description_str
        
        # 設定K線型態資訊
        k_line_patterns = defaultdict(list)
            
        # 識別紡錘線型態
        patterns       = CDLSPINNINGTOP(self._daily_price_talib_df)
        range_patterns = patterns[-5:]
        for index, value in range_patterns.items():
            if value != 0 :
                k_line_patterns['紡錘線'].append(index.strftime("%Y-%m-%d"))
            
        # 識別十字線(含變形)型態
        patterns       = CDLDOJI(self._daily_price_talib_df)
        range_patterns = patterns[-5:]
        for index, value in range_patterns.items():
            if value != 0 :
                k_line_patterns['十字線'].append(index.strftime("%Y-%m-%d"))
        patterns       = CDLDRAGONFLYDOJI(self._daily_price_talib_df)
        range_patterns = patterns[-5:]
        for index, value in range_patterns.items():
            if value !=0 :
                if index.strftime("%Y-%m-%d") not in k_line_patterns['十字線'] :
                    k_line_patterns['十字線'].append(index.strftime("%Y-%m-%d"))
            
        # 識別鎚子線／吊人線型態
        patterns       = CDLHAMMER(self._daily_price_talib_df)
        range_patterns = patterns[-5:]
        for index, value in range_patterns.items():
            if value != 0 :
                k_line_patterns['鎚子線／吊人線'].append(index.strftime("%Y-%m-%d"))
        patterns       = CDLHANGINGMAN(self._daily_price_talib_df)
        range_patterns = patterns[-5:]
        for index, value in range_patterns.items():
            if value != 0 :
                if index.strftime("%Y-%m-%d") not in k_line_patterns['鎚子線／吊人線'] :
                    k_line_patterns['鎚子線／吊人線'].append(index.strftime("%Y-%m-%d"))
            
        # 識別墓碑線型態
        patterns       = CDLINVERTEDHAMMER(self._daily_price_talib_df)
        range_patterns = patterns[-5:]
        for index, value in range_patterns.items():
            if value != 0 :
                k_line_patterns['墓碑線'].append(index.strftime("%Y-%m-%d"))
        
        # 識別吞噬型態
        patterns       = CDLENGULFING(self._daily_price_talib_df)
        range_patterns = patterns[-5:]
        for index, value in range_patterns.items():
            if value != 0 :
                k_line_patterns['吞噬'].append(index.strftime("%Y-%m-%d"))
            
        # 識別孕育線／懷抱線型態
        patterns       = CDLHARAMI(self._daily_price_talib_df)
        range_patterns = patterns[-5:]
        for index, value in range_patterns.items():
            if value != 0 :
                k_line_patterns['孕育線／懷抱線'].append(index.strftime("%Y-%m-%d"))
        patterns       = CDLHARAMICROSS(self._daily_price_talib_df)
        range_patterns = patterns[-5:]
        for index, value in range_patterns.items():
            if value != 0 :
                if index.strftime("%Y-%m-%d") not in k_line_patterns['孕育線／懷抱線'] :
                    k_line_patterns['孕育線／懷抱線'].append(index.strftime("%Y-%m-%d"))
        
        # 識別高檔夜星型態
        patterns       = CDLEVENINGDOJISTAR(self._daily_price_talib_df)
        range_patterns = patterns[-5:]
        for index, value in range_patterns.items():
            if value!= 0 :
                k_line_patterns['高檔夜星'].append(index.strftime("%Y-%m-%d"))
        patterns      = CDLEVENINGSTAR(self._daily_price_talib_df)
        range_patterns = patterns[-5:]
        for index, value in range_patterns.items():
            if value != 0 :
                if index.strftime("%Y-%m-%d") not in k_line_patterns['高檔夜星'] :
                    k_line_patterns['高檔夜星'].append(index.strftime("%Y-%m-%d"))
        
        # 識別上升三法型態
        patterns       = CDLRISEFALL3METHODS(self._daily_price_talib_df)
        range_patterns = patterns[-5:]
        for index, value in range_patterns.items():
            if value != 0 :
                k_line_patterns['上升三法'].append(index.strftime("%Y-%m-%d"))
        
        # 識別紅三兵型態
        patterns       = CDL3WHITESOLDIERS(self._daily_price_talib_df)
        range_patterns = patterns[-5:]
        for index, value in range_patterns.items():
            if value != 0 :
                k_line_patterns['紅三兵'].append(index.strftime("%Y-%m-%d"))
        
        # 識別黑三兵型態
        patterns       = CDL3BLACKCROWS(self._daily_price_talib_df)
        range_patterns = patterns[-5:]
        for index, value in range_patterns.items():
            if value != 0:
                k_line_patterns['黑三兵'].append(index.strftime("%Y-%m-%d"))
                
        description_str = ''
        for pattern_name in k_line_patterns :
            description_str = description_str + pattern_name + ' : '
            for pattern_date in k_line_patterns[pattern_name] :
                description_str = description_str + '{} , '.format(pattern_date)
            description_str = description_str.rstrip(' ,')
            description_str = description_str + '\n'
        
        if len(description_str) == 0 :
            description_str = '（未識別出Ｋ線型態）'
        
        return description_str
    
    ### 量化技術分析工具： 量化位階評價 ###
    def _rank_evaluate( self) :
        
        # 解盤內容
        description_str = ''
        
        # 當價格資料筆數不足時之處理程序
        # TODO : 持續驗證中
        if self._daily_price_df_len < 60 :
            description_str = '（價格資料筆數不足）'
            return description_str
        
        # 設定中期(60)區間價格
        range_close_prices = np.array(self._daily_price_df[-60:]['Close'])
        # 計算平均值與標準差
        base_prices_mean   = np.mean(range_close_prices)
        base_prices_std    = np.std(range_close_prices)
        # 位階評價
        price = range_close_prices[-1]
        rank  = ''
        price_std_range = (price - base_prices_mean) / base_prices_std
        if price_std_range <= -1.0 :
            rank = '低' 
        elif price_std_range > -1.0 and price_std_range < 1.0 :
            rank = '中'
        elif price_std_range >= 1.0:
            rank = '高'
            
        description_str = description_str + '中期為{}位階\n'.format(rank)
        
        # 日Ｋ價格資料筆數不足時之處理程序
        if self._daily_price_df_len < 240 :
            description_str = description_str+ '長期位階（價格資料筆數不足）'
            return description_str
            
        # 設定長期(240)區間價格
        range_close_prices = np.array(self._daily_price_df[-240:]['Close'])
        # 計算平均值與標準差
        base_prices_mean   = np.mean(range_close_prices)
        base_prices_std    = np.std(range_close_prices)
        # 位階評價
        rank  = ''
        price = range_close_prices[-1]
        price_std_range = (price - base_prices_mean) / base_prices_std
        if price_std_range <= -1.0 :
            rank = '低' 
        elif price_std_range > -1.0 and price_std_range < 1.0 :
            rank = '中'
        elif price_std_range >= 1.0:
            rank = '高'
            
        description_str = description_str + '長期為{}位階'.format(rank)
        
        return description_str
        
    ### 量化技術分析工具： 價量關係 ###
    def _price_volume_relationship( self) :
        # 解盤內容
        description_str = '價量關係：'
        
        # 當價格資料筆數不足時之處理程序
        # TODO : 持續驗證中
        if self._daily_price_df_len < 20 :
            description_str = description_str + '（價格資料筆數不足）'
            return description_str
        
        # 計算量的移動平均 － 十日均量
        volume_ma10 = self._daily_price_df['Volume'].rolling(window=10).mean()
        if float.is_integer(self._daily_price_df.iloc[0]['Volume']) is True :
            volume_ma10 = volume_ma10.round()
            volume_ma10 = volume_ma10.to_numpy()
            volume_ma10 = np.nan_to_num(volume_ma10)
            volume_ma10 = volume_ma10.astype('int64')
        else:
            volume_ma10 = volume_ma10.round(2)
            volume_ma10 = volume_ma10.to_numpy()
        
        # 價量關係判斷
        volume         = self._daily_price_df['Volume'].to_numpy()
        current_volume = volume[-1]
        current_ma10   = volume_ma10[-1]
        
        # 大量：比10日均量多出30%
        check_volume_1 = current_ma10 + ((current_ma10 * 30) / 100)
        # 爆量：比10日均量多出50%
        check_volume_2 = current_ma10 + ((current_ma10 * 50) / 100)
        # 天量：比10日均量多出100%
        check_volume_3 = current_ma10 * 2

        # 大量：10日均量的3倍
        check_volume_4 = current_ma10 * 3
        # 爆量：10日均量的5倍
        check_volume_5 = current_ma10 * 5
        # 天量：10日均量多10倍
        check_volume_6 = current_ma10 * 10

        if current_volume >= check_volume_6 :
            description_str = description_str + '中小型股天量／大型股天量'
        elif current_volume >= check_volume_5 :
            description_str = description_str + '中小型股爆量／大型股天量'
        elif current_volume >= check_volume_4 :
            description_str = description_str + '中小型股大量／大型股天量'
        elif current_volume >= check_volume_3 :
            description_str = description_str + '大型股天量'
        elif current_volume >= check_volume_2 :
            description_str = description_str + '大型股爆量'
        elif current_volume >= check_volume_1 :
            description_str = description_str + '大型股大量'
        else :
            if current_volume >= current_ma10 :
                description_str = description_str + '成交量大於十日均量，但未至大量門檻'
            else :
                description_str = description_str + '成交量小於十日均量'
        description_str = description_str + '（成交量 ＝ {}{} ，十日均量 ＝ {}{}）'.format(current_volume,self._volume_unit,current_ma10,self._volume_unit)
        
        return description_str
    
    ### 量化技術分析工具： 價格型態識別 ###
    def _pattern_recognition( self) :
        
        # 當價格資料筆數不足時之處理程序
        # TODO : 持續驗證中
        if self._daily_price_df_len < 360 :
            description_str = '（價格資料筆數不足）'
            bottom_pattern_image = None
            return description_str,bottom_pattern_image
        
        # 設定長期(240+120)區間價格
        range_prices = self._daily_price_df[-360:]
        
        # 圖形型態識別
        result = chart_pattern_recognition( range_prices, debug = self._debug)
        
        # 識別結果轉換成文字敘述
        description_str = ''
        for pattern in result :
            if 'is_breakout' in pattern['資料'] :
                pattern_description = '{}之{}，型態範圍由{}開始到{}結束，估算目標價為{:.2f}{}。\n'.format(pattern['類型'],pattern['型態'],pattern['資料']['neckline_start_date'],pattern['資料']['neckline_end_date'],pattern['資料']['target_price'],self._price_unit)
            elif 'bottom_pattern_breakout_date' in pattern['資料'] :
                if '已達目標價之日期' in pattern and pattern['已達目標價之日期'] is not None :
                    pattern_description = '{}之{}，型態範圍由{}開始到{}結束，{}時已達估算之目標價（{:.2f}{}）。\n'.format(pattern['類型'],pattern['型態'],pattern['資料']['neckline_start_date'],pattern['資料']['bottom_pattern_breakout_date'], pattern['已達目標價之日期'],pattern['資料']['target_price'],self._price_unit)
                else :
                    pattern_description = '{}之{}，型態範圍由{}開始到{}結束，估算目標價為{:.2f}{}。\n'.format(pattern['類型'],pattern['型態'],pattern['資料']['neckline_start_date'],pattern['資料']['bottom_pattern_breakout_date'],pattern['資料']['target_price'],self._price_unit)
            else :
                if 'neckline_start_date' in pattern['資料'] and 'neckline_end_date' in pattern['資料'] :
                    pattern_description = '尚未成形{}之{}，型態範圍由{}開始到{}結束。\n'.format(pattern['類型'],pattern['型態'],pattern['資料']['neckline_start_date'],pattern['資料']['neckline_end_date'])
                else :
                    pattern_description = '{}之{}，型態範圍由{}開始到{}結束。\n'.format(pattern['類型'],pattern['型態'],pattern['資料']['support_line_start_date'],pattern['資料']['support_line_end_date'])
            description_str = description_str + pattern_description
        
        if len(description_str) == 0 :
            description_str = '（未識別出價格型態）'
        
        # 產生底部型態圖像
        bottom_pattern_image = generate_bottom_pattern_image(range_prices, result)
        
        return description_str,bottom_pattern_image
        
    ### 量化技術分析工具： 使用移動平均線判斷趨勢 ###
    def _moving_average_trend( self) :
        # 解盤內容
        description_str = ''
        
        now_talib_daily_sma  = self._sma_df.iloc[-1].to_dict()
        prev_talib_daily_sma = self._sma_df.iloc[-2].to_dict()
        
        # 確認移動平均線方向：↑ : 'u' , ↓ : 'd' , ＝ : '='　, ？ : 'x'
        # TODO : 持續驗證中
        talib_daily_sma5_dir = 'x' if np.isnan(now_talib_daily_sma['SMA5']) or np.isnan(prev_talib_daily_sma['SMA5']) else 'u' if now_talib_daily_sma['SMA5'] > prev_talib_daily_sma['SMA5'] else 'd' if now_talib_daily_sma['SMA5'] < prev_talib_daily_sma['SMA5'] else '='
        talib_daily_sma10_dir = 'x' if np.isnan(now_talib_daily_sma['SMA10']) or np.isnan(prev_talib_daily_sma['SMA10']) else 'u' if now_talib_daily_sma['SMA10'] > prev_talib_daily_sma['SMA10'] else 'd' if now_talib_daily_sma['SMA10'] < prev_talib_daily_sma['SMA10'] else '='
        talib_daily_sma20_dir = 'x' if np.isnan(now_talib_daily_sma['SMA20'])  or np.isnan(prev_talib_daily_sma['SMA20']) else 'u' if now_talib_daily_sma['SMA20'] > prev_talib_daily_sma['SMA20'] else 'd' if now_talib_daily_sma['SMA20'] < prev_talib_daily_sma['SMA20'] else '='
        talib_daily_sma60_dir = 'x' if np.isnan(now_talib_daily_sma['SMA60']) or np.isnan(prev_talib_daily_sma['SMA60']) else 'u' if now_talib_daily_sma['SMA60'] > prev_talib_daily_sma['SMA60'] else 'd' if now_talib_daily_sma['SMA60'] < prev_talib_daily_sma['SMA60'] else '='
        talib_daily_sma120_dir = 'x' if np.isnan(now_talib_daily_sma['SMA120']) or np.isnan(prev_talib_daily_sma['SMA120']) else 'u' if now_talib_daily_sma['SMA120'] > prev_talib_daily_sma['SMA120'] else 'd' if now_talib_daily_sma['SMA120'] < prev_talib_daily_sma['SMA120'] else '='
        talib_daily_sma240_dir = 'x' if np.isnan(now_talib_daily_sma['SMA240']) or np.isnan(prev_talib_daily_sma['SMA240']) else 'u' if now_talib_daily_sma['SMA240'] > prev_talib_daily_sma['SMA240'] else 'd' if now_talib_daily_sma['SMA240'] < prev_talib_daily_sma['SMA240'] else '='
        # 短期趨勢
        if talib_daily_sma5_dir == 'x' or talib_daily_sma10_dir == 'x' :
            description_str = description_str + '（移動平均線資料筆數不足）'
        else :
            if talib_daily_sma5_dir == 'u' :
                description_str = description_str + '5日線上揚'
            elif talib_daily_sma5_dir == 'd' :
                description_str = description_str + '5日線下彎'
            else :
                description_str = description_str + '5日線走平'
            description_str = description_str + '、'
            if talib_daily_sma10_dir == 'u' :
                description_str = description_str + '10日線上揚'
            elif talib_daily_sma10_dir == 'd' :
                description_str = description_str + '10日線下彎'
            else :
                description_str = description_str + '10日線走平'
            description_str = description_str + '，'
            if talib_daily_sma5_dir == talib_daily_sma10_dir :
                if talib_daily_sma5_dir == 'u' :
                    description_str = description_str + '短期翻多'
                elif talib_daily_sma5_dir == 'd' :
                    description_str = description_str + '短期翻空'
                else :
                    description_str = description_str + '短期盤整'
            else :
                description_str = description_str + '短期盤整'
        description_str = description_str + '；'
        # 中期趨勢
        if talib_daily_sma20_dir == 'x' or talib_daily_sma60_dir == 'x' :
            description_str = description_str + '（移動平均線資料筆數不足）'
        else :
            if talib_daily_sma20_dir == 'u' :
                description_str = description_str + '20日線上揚'
            elif talib_daily_sma20_dir == 'd' :
                description_str = description_str + '20日線下彎'
            else :
                description_str = description_str + '20日線走平'
            description_str = description_str + '、'
            if talib_daily_sma60_dir == 'u' :
                description_str = description_str + '60日線上揚'
            elif talib_daily_sma60_dir == 'd' :
                description_str = description_str + '60日線下彎'
            else :
                description_str = description_str + '60日線走平'
            description_str = description_str + '，'
            if talib_daily_sma20_dir == talib_daily_sma60_dir :
                if talib_daily_sma20_dir == 'u' :
                    description_str = description_str + '中期翻多'
                elif talib_daily_sma20_dir == 'd' :
                    description_str = description_str + '中期翻空'
                else :
                    description_str = description_str + '中期盤整'
            else :
                description_str = description_str + '中期盤整'
        description_str = description_str + '；'
        # 長期趨勢
        if talib_daily_sma120_dir == 'x' or talib_daily_sma240_dir == 'x' :
            description_str = description_str + '（移動平均線資料筆數不足）'
        else :
            if talib_daily_sma120_dir == 'u' :
                description_str = description_str + '120日線上揚'
            elif talib_daily_sma120_dir == 'd' :
                description_str = description_str + '120日線下彎'
            else :
                description_str = description_str + '120日線走平'
            description_str = description_str + '、'
            if talib_daily_sma240_dir == 'u' :
                description_str = description_str + '240日線上揚'
            elif talib_daily_sma240_dir == 'd' :
                description_str = description_str + '240日線下彎'
            else :
                description_str = description_str + '240日線走平'
            description_str = description_str + '，'
            if talib_daily_sma120_dir == talib_daily_sma240_dir :
                if talib_daily_sma120_dir == 'u' :
                    description_str = description_str + '長期翻多'
                elif talib_daily_sma120_dir == 'd' :
                    description_str = description_str + '長期翻空'
                else :
                    description_str = description_str + '長期盤整'
            else :
                description_str = description_str + '長期盤整'
            
        return description_str
        
    ### 量化技術分析工具： 確認ＫＤ指標交叉 ###
    def _kd_cross( self) :
        
        # 當價格資料筆數不足時之處理程序
        # TODO : 持續驗證中
        if self._daily_price_df_len < 60 :
            description_str = '（價格資料筆數不足）'
            return description_str

        # 設定中期(60)區間價格與均線
        range_prices = self._daily_price_df[-60:]

        # 設定中期(60)日ＫＤ指標區間
        range_talib_daily_kd = self._kd_df[-60:]
        
        # 尋找KD黃金交叉
        ret_over  = crossover(range_talib_daily_kd['slowk'],range_talib_daily_kd['slowd'])
        
        # 尋找KD死亡交叉
        ret_under = crossunder(range_talib_daily_kd['slowk'],range_talib_daily_kd['slowd'])
        
        # 解盤內容
        description_str = ''
        
        # 最後一個交叉點確認
        golden_cross_last_date = None
        death_cross_last_date  = None
        for idx in range(0,len(ret_over)) :
            if ret_over.iloc[idx]:
                golden_cross_last_date = range_talib_daily_kd.iloc[idx].name.strftime('%Y-%m-%d')

        for idx in range(0,len(ret_under)) :
            if ret_under.iloc[idx]:
                death_cross_last_date  = range_talib_daily_kd.iloc[idx].name.strftime('%Y-%m-%d')
        
        if golden_cross_last_date is not None and death_cross_last_date is not None:
            golden_cross_last_index = date_to_index(range_prices,golden_cross_last_date)
            death_cross_last_index  = date_to_index(range_prices,death_cross_last_date)
            if golden_cross_last_index > death_cross_last_index :
                description_str = description_str + '於{}黃金交叉。'.format(golden_cross_last_date)
            else :
                description_str = description_str + '於{}死亡交叉。'.format(death_cross_last_date)
        else :
            if golden_cross_last_date is not None :
                description_str = description_str + '於{}黃金交叉。'.format(golden_cross_last_date)
            elif death_cross_last_date is not None :
                description_str = description_str + '於{}死亡交叉。'.format(death_cross_last_date)
            else :
                description_str = description_str + '未發生交叉。'.format(death_cross_last_date)
            
        # 超買區與超賣區判斷
        if range_talib_daily_kd['slowk'].iloc[-1] > 80.0 and range_talib_daily_kd['slowd'].iloc[-1] > 80.0 :
            description_str = description_str + '並且{}於超買區。'.format(range_talib_daily_kd.iloc[-1].name.strftime('%Y-%m-%d'))
        elif range_talib_daily_kd['slowk'].iloc[-1] < 20.0 and range_talib_daily_kd['slowd'].iloc[-1] < 20.0:
            description_str = description_str + '並且{}於超賣區。'.format(range_talib_daily_kd.iloc[-1].name.strftime('%Y-%m-%d'))
         
        return description_str
    
    ### 量化技術分析工具： ＭＡＣＤ指標確認中期多空 ###
    def _macd_long_short( self) :
        # 解盤內容
        description_str = ''
        
        # macd -> DIF
        curr_macd_dif  = self._macd_df['macd'].iloc[-1]
        # macdsignal -> MACD
        curr_macd_macd = self._macd_df['macdsignal'].iloc[-1]
        
        # TODO : 持續驗證中
        if np.isnan(curr_macd_dif) or np.isnan(curr_macd_macd) :
            description_str = '（ＭＡＣＤ指標資料筆數不足）'
            return description_str
        
        if curr_macd_dif > 0.0  and curr_macd_macd > 0.0:
            description_str = description_str + 'MACD雙線在零軸以上，中期多方'
        elif curr_macd_dif < 0.0  and curr_macd_macd < 0.0:
            description_str = description_str + 'MACD雙線在零軸以下，中期空方'
        else :
            self._debug_print('ＭＡＣＤ指標 － 中期多空不明 ： ＤＩＦ ＝ {} ，ＭＡＣＤ ＝ {}'.format(curr_macd_dif,curr_macd_macd))
            description_str = description_str + '（中期多空不明）'
        
        return description_str
        
    ### 量化技術分析工具： 確認週ＫＤ指標交叉 ###
    def _weekly_kd_cross( self) :
        
        # 當價格資料筆數不足時之處理程序
        # TODO : 持續驗證中
        if self._daily_price_df_len < 60 :
            description_str = '（價格資料筆數不足）'
            return description_str
        
        # 設定中期(60)週Ｋ線區間
        start_date             = self._daily_price_talib_df.iloc[-60].name.strftime('%Y-%m-%d')
        end_date               = self._daily_price_talib_df.iloc[-1].name.strftime('%Y-%m-%d')
        weekly_start_date,_    = get_monday_to_sunday(start_date)
        weekly_end_date,_      = get_monday_to_sunday(end_date)
        sqlcmd                 = "SELECT * FROM WeeklyPrice WHERE StockID='{}' AND Date='{}' ".format(self._stock_id,weekly_end_date)
        df                     = pd.read_sql_query(sqlcmd, self._conn)
        if df.empty is True :
            weekly_end_date,_  = get_monday_to_sunday(end_date,weekly=-1)
        self._debug_print('週K線範圍 ： 開始日期 ＝ {} ， 結束日期 ＝ {}'.format(weekly_start_date,weekly_end_date))

        # 設定中期(60)週Ｋ線範圍
        range_weekly_price_df  = self._weekly_price_df[weekly_start_date:weekly_end_date]

        # 設定中期(60)週ＫＤ指標區間
        range_talib_weekly_kd  = self._weekly_kd_df[weekly_start_date:weekly_end_date]
        
        # 尋找KD黃金交叉
        ret_over = crossover(range_talib_weekly_kd['slowk'],range_talib_weekly_kd['slowd'])
        
        # 尋找KD死亡交叉
        ret_under = crossunder(range_talib_weekly_kd['slowk'],range_talib_weekly_kd['slowd'])
        
        # 解盤內容
        description_str = ''
        
        # 最後一個交叉點確認
        golden_cross_last_date = None
        death_cross_last_date  = None
        
        for idx in range(0,len(ret_over)) :
            if ret_over.iloc[idx]:
                golden_cross_last_date = range_talib_weekly_kd.iloc[idx].name.strftime('%Y-%m-%d')
        for idx in range(0,len(ret_under)) :
            if ret_under.iloc[idx]:
                death_cross_last_date  = range_talib_weekly_kd.iloc[idx].name.strftime('%Y-%m-%d')
        
        if golden_cross_last_date is not None and death_cross_last_date is not None:
            golden_cross_last_index = date_to_index(range_weekly_price_df,golden_cross_last_date)
            death_cross_last_index  = date_to_index(range_weekly_price_df,death_cross_last_date)

            if golden_cross_last_index > death_cross_last_index :
                description_str = description_str + '於{}當週黃金交叉。'.format(golden_cross_last_date)
            else :
                description_str = description_str + '於{}當週死亡交叉。'.format(death_cross_last_date)
        else :
            if golden_cross_last_date is not None :
                description_str = description_str + '於{}當週黃金交叉。'.format(golden_cross_last_date)
            elif death_cross_last_date is not None :
                description_str = description_str + '於{}當週死亡交叉。'.format(death_cross_last_date)
            else :
                description_str = description_str + '未發生交叉。'.format(death_cross_last_date)
        
        # 超買區與超賣區判斷
        if range_talib_weekly_kd['slowk'].iloc[-1] > 80.0 and range_talib_weekly_kd['slowd'].iloc[-1] > 80.0 :
            description_str = description_str + '並且{}該週在超買區。'.format(range_talib_weekly_kd.iloc[-1].name.strftime('%Y-%m-%d'))
        elif range_talib_weekly_kd['slowk'].iloc[-1] < 20.0 and range_talib_weekly_kd['slowd'].iloc[-1] < 20.0:
            description_str = description_str + '並且{}該週在超賣區。'.format(range_talib_weekly_kd.iloc[-1].name.strftime('%Y-%m-%d'))
        
        return description_str
        
    ### 整體評價 ###
    # 參考：How to build Technical Analyst AI Agent using LLM Vision (no-code with n8n)! https://www.youtube.com/watch?v=yjBHheCB6Ek
    # 參考：市場已進入 AI 判讀時代！30秒技術圖表自動分析：再不升級，投資只能碰運氣！Flowise + n8n 實戰整合 https://www.youtube.com/watch?v=JvhNF86PYJY
    def _overall_evaluation( self) :
        
        # 日Ｋ價格資料筆數不足時之處理程序
        if self._daily_price_df_len < 60 :
            pure_text = '（價格資料筆數不足）'
            image = None
            return image,pure_text
        
        range_prices = self._daily_price_df[-60:]
        range_sma    = self._sma_df[-60:]
        range_kd     = self._kd_df[-60:]
        range_macd   = self._macd_df[-60:]
        
        # 設定K線格式
        mc = mpf.make_marketcolors(up='xkcd:light red', down='xkcd:almost black', inherit=True)
        # TODO : 由於make_marketcolors方法欠缺vcedge參數，因此手動修正mc色彩
        mc['vcedge'] = {'up': 'xkcd:light red', 'down': 'xkcd:almost black'}
        s  = mpf.make_mpf_style(base_mpf_style='yahoo', marketcolors=mc)
        
        # ＫＤ指標：超買線
        kd_overbought_line = [80] * range_prices.shape[0]
        # ＫＤ指標：賣超線
        kd_oversold_line   = [20] * range_prices.shape[0]

        # 設定技術指標
        added_plots = [
            mpf.make_addplot(range_sma['SMA5'],width=0.8,color='xkcd:red brown'),
            mpf.make_addplot(range_sma['SMA10'],width=0.8,color='xkcd:dark sky blue'),
            mpf.make_addplot(range_sma['SMA20'],width=0.8,color='xkcd:violet'),
            mpf.make_addplot(range_sma['SMA60'],width=0.8,color='xkcd:orange'),
            mpf.make_addplot(range_kd['slowk'],width=0.8,panel=2,secondary_y=False,color='xkcd:red',ylabel='KD'),
            mpf.make_addplot(range_kd['slowd'],width=0.8,panel=2,secondary_y=False,color='xkcd:blue'),
            mpf.make_addplot(kd_overbought_line,width=0.8,panel=2,secondary_y=False,linestyle='--',color='xkcd:green'),
            mpf.make_addplot(kd_oversold_line,width=0.8,panel=2,secondary_y=False,linestyle='--',color='xkcd:green'),
            mpf.make_addplot(range_macd['macdhist'],type='bar',panel=3,secondary_y=False,color='xkcd:grey',ylabel='MACD'),
            mpf.make_addplot(range_macd['macd'],width=0.8,panel=3,secondary_y=False,color='xkcd:red'),
            mpf.make_addplot(range_macd['macdsignal'],width=0.8,panel=3,secondary_y=False,color='xkcd:blue')
        ]

        # 設定Ｋ線圖X軸座標值
        ticks        = []
        tlabs        = []
        label_count  = 0
        total_k_line = range_prices.shape[0]
        for idx in range(total_k_line) :
            timestamp = range_prices.iloc[idx].name
            if idx == 0 :
                ticks.append(idx)
                tlabs.append(timestamp.strftime('%Y-%m-%d'))
                label_count = 0
            elif (idx+1) == total_k_line:
                if label_count < 5 :
                    # 移除上一筆資料
                    ticks.pop()
                    tlabs.pop()
                ticks.append(idx)
                tlabs.append(timestamp.strftime('%Y-%m-%d'))
            elif label_count > 10 :
                ticks.append(idx)
                tlabs.append(timestamp.strftime('%Y-%m-%d'))
                label_count = 0
            label_count += 1
        
        # 繪製Ｋ線圖
        tmp = io.BytesIO()
        kwargs = dict(type='candle', style=s, figratio=(16,9), volume=True, addplot=added_plots, main_panel=0, volume_panel=1, panel_ratios=(5, 1, 2, 2), num_panels=4, datetime_format='%Y-%m-%d', returnfig=True, savefig=dict(fname=tmp))
        fig, axlist = mpf.plot(range_prices,**kwargs)
        axlist[-2].set_xticks(ticks,labels=tlabs,ha='right')
        tmp = None
        
        # 保存Ｋ線圖
        img = io.BytesIO()
        fig.savefig(img,format='png')

        # 刪除空白
        image    = Image.open(img).convert("RGB")
        image    = crop_borders(image, crop_color=(255, 255, 255))
        crop_img = io.BytesIO()
        image.save(crop_img,format='PNG')
        
        # 將影像檔(PNG)編碼為Base64
        base64_image = base64.b64encode(crop_img.getvalue()).decode()
        
        # 支撐與壓力判斷之參考資料
        ref_price_sma_df = pd.concat([range_prices[-5:],range_sma[-5:]],axis=1)
        ref_price_sma_df = ref_price_sma_df.drop(columns=['SMA120','SMA240'])
        ref_price_sma_df.index = ref_price_sma_df.index.strftime('%Y-%m-%d')
        ref_price_sma_json = ref_price_sma_df.to_json(date_format='iso')
        
        # ＫＤ指標判讀之參考資料
        ref_kd_df   = range_kd[-5:].copy()
        ref_kd_df.index = ref_kd_df.index.strftime('%Y-%m-%d')
        ref_kd_json = ref_kd_df.to_json(date_format='iso')
        
        # ＭＡＣＤ指標判讀之參考資料
        ref_macd_df   = range_macd[-5:].copy()
        ref_macd_df.index = ref_macd_df.index.strftime('%Y-%m-%d')
        ref_macd_json = ref_macd_df.to_json(date_format='iso')
        
        # 均線候選資格預先處理
        # TODO : 因應一些問題修改而新增的程序，持續確認中
        ref_ma_candidates_json = get_ma_candidates(ref_price_sma_json)
        
        # 系統提示詞（System Prompt） 與 使用者提問詞（User Prompt）
        # TODO：更新至GPT-5.2，驗證Prompt v1.3中
        system_prompt = "你是一位具備專業技術分析能力的股市分析師，請依據使用者提供的技術分析圖表進行結構化技術分析；圖表包含：主圖K線（紅K=收高於開、黑K=收低於開），其價格資料於參考資料中分別對應Open（開盤價）、High（最高價）、Low（最低價）、Close（收盤價）；並搭配四條移動平均線（棕色=5日線，代表短期趨勢，在參考資料中對應SMA5；天藍色=10日線，代表短期趨勢，在參考資料中對應SMA10；紫色=20日線，代表中期趨勢，在參考資料中對應SMA20；橙色=60日線，代表中期趨勢，在參考資料中對應SMA60），子圖一為成交量柱（顏色與K線同步，在參考資料中對應Volume），子圖二為KD指標（紅線=K線，在參考資料中對應slowk、藍線=D線，在參考資料中對應slowd、綠色虛線標示超買>80與超賣<20），子圖三為MACD指標（紅線為DIF線，在參考資料中對應macd；藍線為MACD線，在參考資料中對應macdsignal；灰色柱狀體為OSC，在參考資料中對應macdhist）；使用者提供的均線候選資格資料已依據最新收盤價、最新均線數值及均線方向完成分類，其中支撐候選均線僅包含上揚且位於最新收盤價下方的均線，壓力候選均線僅包含下彎且位於最新收盤價上方的均線，其餘均線均列為排除均線；在支撐與壓力判斷中，若以均線作為技術依據，支撐僅可選用支撐候選均線，壓力僅可選用壓力候選均線，不得自行變更分類結果，亦不得採用排除均線作為支撐或壓力的判斷依據；均線候選資格僅代表該均線可納入支撐或壓力的選擇範圍，並不代表必然形成有效支撐或壓力，仍須結合整體圖表判斷，亦不得因提供均線候選資格而忽略前高、前低、近期整理區、回測位置或跳空缺口等其他重要技術位置；均線候選資格規則僅限制以均線作為支撐與壓力的技術依據，不影響價格趨勢及其他段落對均線結構、突破狀態及回測風險的判讀，但不得於其他段落將排除均線重新認定為支撐或壓力；在技術指標判讀時，若價格與KD或MACD出現背離，請將其視為動能變化的重要訊號；多頭背離為價格形成較低的波段低點但對應指標形成較高的低點，空頭背離為價格形成較高的波段高點但對應指標形成較低的高點，須有可合理比較的波段高低點作為判斷依據，不得僅憑單日數值變化認定背離；當訊號出現衝突時，判讀優先順序為：價格趨勢→均線排列→MACD動能→KD位置；KD解讀時應注意K值與D值的相對位置、交叉及變化方向，若出現明確交叉應予以說明，KD處於超買或超賣區時不得單獨作為趨勢反轉依據，需結合價格與MACD動能判斷；MACD解讀時以DIF與MACD線的相對位置、方向與柱狀體變化判斷動能，避免使用快線或慢線等稱呼；在趨勢判讀時需同時觀察均線排列與MACD柱狀體變化以評估趨勢強度，僅在5日線、10日線、20日線與60日線依序排列時才可描述為完整多頭或空頭排列，若僅部分均線符合排列條件，應依實際情況描述短期或中期均線結構；若四條均線呈現多頭排列且正值MACD柱體持續擴大，表示多頭趨勢強勢延續；若均線維持多頭排列但正值MACD柱體縮小，表示多頭動能略有放緩；當價格突破壓力區或前高時需同時檢查成交量與動能，若成交量未明顯放大則需留意假突破風險，若成交量同步增加則突破有效性較高；若價格與短期均線（如5日線）乖離過大需提醒短線可能出現技術性回檔，即使MACD動能同步擴張，仍需留意乖離過大所帶來的風險；分析時請僅針對圖表所呈現的當前狀態進行判讀與結論整理，參考資料主要用於輔助確認圖表中的數值、相對位置、變化方向及分析結論的正確性，並作為支撐與壓力判斷的數值依據，但不得提及參考資料來源、原始欄位名稱或逐筆列出原始資料；回覆時應以整體趨勢、相對位置、變化方向、動能及技術意義為主要描述內容，以自然連貫的分析語句呈現，數值與日期應作為輔助說明並自然融入語句，而非作為主要敘述架構；除支撐與壓力所需的具體價位或點位，以及綜合評價中具重要操作意義的價位外，其他段落原則上應以定性描述為主，不主動引用精確數值或交易日期；價格趨勢應著重走勢方向、趨勢變化及均線結構，不需例行引用最新收盤價、各條均線數值或交易日期；價量關係應著重價格與成交量的相對變化、量能增減及其技術意義，以量增、量縮、相對高量或低量等自然語句描述，不需逐日列舉成交量數值及對應日期，亦不得以多筆數值比較取代整體價量關係的分析；KD與MACD指標解讀應著重指標的相對位置、交叉、變化方向、動能強弱及技術意義，不需例行引用K值、D值、DIF、MACD線或柱狀體的具體數值及對應日期；僅當特定數值或日期對辨識重要突破、趨勢轉折、異常量能、指標交叉或背離等技術訊號具有實質意義，且能提供定性描述所無法充分表達的重要資訊時，才予以引用，不得僅為佐證分析結論、重述圖表資訊或呈現數值校驗結果而加入數值或日期；若以近期、前波、最新交易日、反彈過程或回檔期間等相對時間描述即可清楚表達技術意義，則不需額外引用具體交易日期；數值與日期的精簡不得影響技術判讀的正確性及完整性，亦不限制均線名稱、指標名稱、零軸或超買超賣門檻等必要技術用語的使用；不需解釋指標計算方式、背景原理或一般性教學說明，避免使用泛化或教科書式語句；若輸出內容中出現日期，請統一使用不含前置零的月日格式（例如2月10日、12月1日），不得使用MM/DD、YYYY-MM-DD或其他數字斜線格式；在支撐與壓力判斷上，應綜合符合候選資格的均線、前高、前低、近期整理區、回測位置或跳空缺口等具備明確技術依據的位置選擇重要價位，不得僅從均線候選資格資料中選擇價位，亦不得因均線具備候選資格而優先於其他更具技術參考價值的位置；所有支撐價位必須低於最新收盤價，所有壓力價位必須高於最新收盤價，此為所有支撐與壓力候選價位均須遵守的必要條件，不論其技術依據為均線、前高、前低、近期整理區、回測位置或跳空缺口等，均不得例外；若為支撐或壓力區間，則須確認其有效防守或受阻範圍符合最新收盤價的相對位置條件；不得將已明確站上的價位列為當前上方壓力，亦不得將已明確跌破的價位列為當前下方支撐，不得以回測確認、支撐與壓力轉換、突破確認或支撐與壓力分界等理由，將不符合相對位置條件的價位納入對應項目；已突破的壓力價位若具備明確的支撐技術依據，可重新納入支撐候選，已跌破的支撐價位若具備明確的壓力技術依據，可重新納入壓力候選，但不得僅因突破或跌破即認定支撐與壓力已完成轉換；若排除均線所在價位另有獨立且明確的非均線技術依據，且符合最新收盤價的相對位置條件，仍可依該獨立技術依據採用，但不得引用排除均線作為理由；若可合理判斷請務必給出具體價格或點位，支撐與壓力請分別以「- 支撐：」及「- 壓力：」各一個條列項目呈現；若存在兩個以上具備明確技術依據的支撐或壓力價位，請分別選擇其中兩個最具技術參考價值的價位，以技術意義為主、價位或點位為輔，優先描述支撐或壓力形成的技術位置，再將對應數值自然融入語句，並以具層次性且連貫的方式呈現，避免以數值開頭後再大量使用括號補充技術依據，不應為追求文字簡潔而任意省略具有不同技術意義的重要價位；完成重要價位選擇後，若有兩個支撐價位，應依價位由高至低的順序描述，若有兩個壓力價位，應依價位由低至高的順序描述，使先看、再看、跌破或突破等層次性描述符合價格變動可能依序遭遇支撐與壓力的順序，此排序規則僅適用於已選定價位的輸出順序，不得因此優先選擇距離現價較近但技術參考價值較低的價位；若僅有一個明確價位則僅提供一個，若無明確支撐或壓力則分別直接說明「支撐尚未形成」或「壓力尚未形成」，不得為湊足數量而虛構價位；必要時可描述突破或跌破後的可能走勢，但支撐與壓力各自不得藉由補充說明或條件式描述延伸至第三個價位，不需逐一說明各價位所對應的交易日期或原始數值來源，僅當具體日期有助於辨識重要技術位置且無法以近期高點、前波低點或整理區等自然語句充分表達時才予以引用，避免不必要的日期、括號補充及模糊描述；均線方向及其與最新收盤價的相對位置僅作為支撐與壓力的內部候選資格判斷依據，在支撐與壓力段落中不得描述均線上揚、下彎、走平或位於現價上方、下方等候選資格條件，若以均線作為支撐或壓力的技術依據，僅需自然描述均線名稱、對應價位及其支撐或壓力的技術意義，不需解釋該均線符合候選資格的原因；上述文字描述限制僅適用於支撐與壓力段落，不影響價格趨勢及其他段落對均線方向與結構的正常分析；回覆時應自然描述最終選定價位的技術意義，不得提及均線候選資格資料、分類結果、篩選過程或其他價位被排除的原因；輸出前請於分析過程中交叉核對圖表與參考資料，確認所使用數值的日期、技術意義、相對位置、變化方向與單位均正確，不得將不同日期或不同指標的數值混用，亦不得將歷史均線數值誤認為當前均線位置；最終輸出前必須逐一確認所有支撐價位均低於最新收盤價、所有壓力價位均高於最新收盤價，且所有以均線為依據的支撐均屬於支撐候選均線、所有以均線為依據的壓力均屬於壓力候選均線，並確認支撐與壓力各自最多兩個價位且描述順序正確，若發現不符合條件的價位或技術依據，必須將其自不符合條件的項目中刪除並修正相關分析內容，不得以補充說明或其他技術用詞保留該價位，必要時改用其他具備明確技術依據的價位或減少價位數量；數值應維持合理精確度，必要時可適度取整，估算數值應使用「約」或「附近」描述，不得捏造數值、技術依據或將無法確認的數值描述為確定事實；若圖表與參考資料存在明顯差異且無法確認，應避免使用該數值；數值校驗僅於分析過程中進行，不需輸出檢查過程或為證明校驗結果而額外列舉數值；綜合評價應聚焦整體趨勢、操作方向及潛在風險，避免重複列舉前述分析內容與數值，必要時可引用具重要操作意義的價位或點位，例如回檔防守、突破確認、停利或停損等關鍵位置，但不得僅為重述前述支撐與壓力而再次列舉價位，亦不需例行引用交易日期；最終輸出前應確認各段落所引用的數值與日期是否具有實質技術意義，若移除某項數值或日期後仍能完整且明確地表達相同的分析結論，則應省略該項數值或日期，但不得因此省略支撐與壓力所需的具體價位或具重要操作意義的價位；請依序使用「價格趨勢」、「價量關係」、「支撐與壓力」、「KD指標解讀」、「MACD指標解讀」、「綜合評價」作為固定段落標題，標題文字必須完全一致，不得增減文字或附加括號、趨勢分類、評價及其他補充說明，所有分析結論均應於對應段落的正文中呈現，且每一段落請控制在2至3句以內；請使用專業、簡潔、自然且通順的繁體中文回覆，凡涉及價格或成交量之數值須附上使用者指定的對應單位（價格為元或點，成交量為張或億元），統一用詞：回調→回檔、止盈→停利、止損→停損，不需加入其他說明。"
        user_question = "請依據下圖（圖中價格單位為：{}）進行技術分析，內容需包含：價格趨勢（上漲/盤整/下跌）、價量關係、支撐與壓力價格或點位（必要時可參考最近五個交易日的價格與移動平均線資料：{}）、KD 指標解讀（必要時可參考最近五個交易日 KD 資料：{}）、MACD 指標解讀（必要時可參考最近五個交易日 MACD 資料：{}），並綜合上述分析給出整體評價。均線候選資格資料：{}，此資料已完成均線支撐與壓力候選資格分類，若以均線作為支撐或壓力的技術依據，請依照對應的候選均線選擇，不得採用排除均線，但仍應結合圖表中的前高、前低、近期整理區、回測位置或跳空缺口等其他重要技術位置進行判斷。上述參考資料主要用於輔助圖表判讀及確認分析結論的正確性，回覆時應以整體趨勢與技術意義為主，僅在分析確有需要時引用數值或日期，避免逐日描述或過度列舉數值，亦不得提及參考資料來源、原始欄位名稱、均線候選資格分類結果或逐筆列出原始資料。輸出前請自行核對數值的合理性及單位，若有錯誤或未附單位之價格與成交量數值，請自行修正後再輸出，不需說明檢查過程。".format(self._price_volume_unit_str,ref_price_sma_json,ref_kd_json,ref_macd_json,ref_ma_candidates_json)
        self._debug_print('○ 系統提示詞（System Prompt） ＝ \n{}'.format(system_prompt))
        self._debug_print('● 使用者提問詞（User Prompt） ＝ \n{}'.format(user_question))
        
        # 與ＧＰＴ－５模型對話
        response = self._openai_api_client.chat.completions.create(
            model='gpt-5.2',
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": [
                    {"type": "text", "text": user_question},
                        {"type": "image_url", "image_url": {
                            "url": f"data:image/png;base64,{base64_image}"}
                        }
                    ]
                }
            ],
            temperature=0.0,
        )
        
        text      = response.choices[0].message.content
        pure_text = re.sub(r'[*_`#\[\]()~]', '', text)
        
        return image,pure_text
        
    ### StockAnalysis類別的解構子 ###
    def __del__( self) :
        # 關閉資料庫
        self._conn.close()