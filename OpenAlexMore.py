import threading
import time
import os
from concurrent.futures import ThreadPoolExecutor
from random import randint

import pandas as pd
import pyalex
from pyalex import Works, Authors, Sources, Institutions, Topics, Publishers, Funders
from pyalex import config
import json
from utils import Utils
# import gender_guesser.detector as gender
# import pygender3
from ucimlrepo import fetch_ucirepo
import numpy as np



class OpenAlex:

    def __init__(self):
        # df = utils.load_csv_data_to_df('scholars_data_clean.csv')
        df = utils.load_csv_data_to_df('full4_with_i10.csv')

        df = df.dropna(subset=['scholar_name'])

        # df_peers = utils.load_csv_data_to_df('sample_scholars_and_peers_data_clean.csv')
        # df_peers = df_peers.dropna(subset=['scholar_name'])
        # df_combined = pd.concat([df, df_peers], ignore_index=True)
        df_combined = df.dropna(subset=['scholar_name'])
        df_combined = df_combined.drop_duplicates(subset=['id'])
        df_combined['institute'].replace('', np.nan, inplace=True)

        df_combined = df_combined.dropna(subset=['institute'])

        df_combined['works_count'] = pd.to_numeric(df_combined['works_count'], errors='coerce').fillna(0).astype(int)
        df_combined['cited_by_count'] = pd.to_numeric(df_combined['cited_by_count'], errors='coerce').fillna(0).astype(
            int)
        df_combined['h-index'] = pd.to_numeric(df_combined['h-index'], errors='coerce').fillna(0).astype(int)

        df_combined = df_combined.loc[df_combined['works_count'] > 0]
        self.df = df_combined

        con_file = open("conf.json")
        config_file = json.load(con_file)
        con_file.close()
        pyalex.config.email = config_file['email']
        pyalex.config.max_retries = 2
        pyalex.config.retry_backoff_factor = 0.1
        pyalex.config.retry_http_codes = [429, 500, 503, 403]

    def get_authors_data(self,df):
        chunk = df.copy()  # Work on a copy to avoid side-effects
        for id in chunk['id']:
            i10,academic_start_year,most_citations=self.get_authors_data_by_id(id)
            chunk.loc[chunk['id']==id,['i10','academic_start_year','most_citations']]=i10,academic_start_year,most_citations
        return chunk

    def get_authors_data_by_id(self, id):
        i10=-1
        academic_start_year=2025
        most_citations=-1

        for i in range(5):
            try:
                time.sleep(1)
                author_data=Authors().filter(openalex='https://openalex.org/'+id).get()
                if author_data != None and len(author_data) > 0:
                    data = author_data[0]
                    i10 = data['summary_stats']['i10_index']
                    print(id)
                    break
            except:
                print('got excp in authors')
                time.sleep(randint(1,3))
                continue
        for i in range(5):
            try:
                author_works_data = Works().filter(author={"id": id}).paginate(per_page=200)
                for page in author_works_data:
                    # print(len(page))
                    for paper in page:
                        pub_year=paper['publication_year']
                        if pub_year<academic_start_year:
                            academic_start_year=pub_year
                        cites=paper['cited_by_count']
                        if cites>most_citations:
                            most_citations=cites
                break
            except:
                print('got excp in works')
                time.sleep(randint(1,3))
        return i10,academic_start_year, most_citations

    def set_file_for_eps_index(self):
        df = utils.load_csv_data_to_df('full1_with_i10_more.csv')
        df=df.loc[df['i10']>-1]
        df=df.loc[df['h-index']>0]
        df=df.loc[df['academic_start_year']<2025]
        df=df.loc[df['most_citations']>0]
        df=df.loc[df['Gender']!='N']
        new_df=df[['id','Gender','i10','h-index','most_citations','academic_start_year']]
        new_df=new_df.rename(columns={'id':'personID','Gender':'gender','h-index':'h','most_citations':'maxcit','academic_start_year':'firstyrpub'})
        utils.write_to_csv(new_df,'full1_eps_index.csv')



if __name__ == '__main__':
    utils = Utils()
    openAlex = OpenAlex()
    openAlex.set_file_for_eps_index()
    # Create a list to hold the thread objects
    current_df=openAlex.df.loc[openAlex.df['i10']==-1]
    threads = []

    # Launch  threads
    # chunks1 = np.array_split(openAlex.df, 10)
    # count=0
    # for chunk in chunks1:
    #     count+=1
    #     utils.write_to_csv(chunk, 'full_df'+str(count)+'.csv')
    chunks = np.array_split(current_df, 100)


    # Create a ThreadPoolExecutor with  worker threads and process each chunk
    with ThreadPoolExecutor(max_workers=100) as executor:
        futures = [executor.submit(openAlex.get_authors_data, chunk) for chunk in chunks]
        result_chunks = [future.result() for future in futures]# Wait for all threads to finish

    updated_df = pd.concat(result_chunks).sort_index()

    print(updated_df.head(20))
    utils.write_to_csv(updated_df,'full4_with_i10_more.csv')
