import numpy as np
import pandas as pd

sorted_filelist = ['IRM_MEETINGMINUTES.xls',
                'IRM_MEETINGMINUTES1.xls',
                'IRM_MEETINGMINUTES2.xls',
                'IRM_MEETINGMINUTES3.xls',
                'IRM_MEETINGMINUTES4.xls',
                'IRM_MEETINGMINUTES5.xls',
                'IRM_MEETINGMINUTES6.xls',
                'IRM_MEETINGMINUTES7.xls',
                'IRM_MEETINGMINUTES8.xls',
                'IRM_MEETINGMINUTES9.xls',
                'IRM_MEETINGMINUTES10.xls',
                'IRM_MEETINGMINUTES11.xls',
                'IRM_MEETINGMINUTES12.xls']

table_sum = pd.DataFrame()
for name in sorted_filelist:
    print(f"processing: {name}")
    df = pd.read_excel(f'/Users/cooperdelfino/Library/CloudStorage/OneDrive-HongKongBaptistUniversity/Desktop/HSU/site visit/{name}')
    df = df.drop([0,1],axis=0).reset_index().drop('index',axis=1)
    print(len(df))
    table_sum = pd.concat((table_sum, df), ignore_index=True)
    print(len(table_sum))
table_sum.to_parquet('./site_visit_table_sum.parquet')


table = pd.read_parquet('./site_visit_table_sum.parquet')

# conduct topic analysis on the 'Question' and 'Answer' columns

# 1. Using transformers
from transformers import AutoTokenizer, AutoModel
import pandas as pd
import jieba_fast as jieba

# 加载预训练的中文BERT模型和tokenizer
model_name = 'bert-base-chinese'
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name)

df = pd.read_parquet('./site_visit_table_sum.parquet')

# 定义一个分词函数
def tokenize(text):
    return list(jieba.cut(text))

# tokenize('截至报告期末，贸易融资余额2815亿，较年初增长21%，不良率继续保持低位0.28%。')



# 2. Using gensim
from gensim import corpora, models
import pandas as pd
import jieba_fast as jieba
import re

def tokenize(text):
    # 去除标点符号
    text = re.sub('[^\w.\s]','',text) 
    # 分词
    words = jieba.cut(text)
    # 返回分词后的结果
    return ' '.join(words)

# tokenize('截至报告期末，贸易融资余额2815亿，较年初增长21%，不良率继续保持低位0.28%。')

df = pd.read_parquet('./site_visit_table_sum_tokenized.parquet')

df['Question'] = df['Question'].astype(str)
df['Answer'] = df['Answer'].astype(str)

df['text_combined'] = df['Question'].apply(tokenize) + ' ' + df['Answer'].apply(tokenize)
df.to_parquet('./site_visit_table_sum_tokenized.parquet')


# 准备文本数据，用于后续的 LDA 模型
texts = [text.split() for text in df['text_combined']]
dictionary = corpora.Dictionary(texts)
corpus = [dictionary.doc2bow(text) for text in texts]

# 使用gensim库中的LDA模型进行主题分析
lda = models.LdaModel(corpus=corpus, id2word=dictionary)

df_test = df.head(8)



