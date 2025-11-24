import numpy as np

from utils import Utils
from elsapy.elsprofile import ElsAuthor, ElsAffil
from elsapy.elssearch import ElsSearch
import json
import pandas as pd
import threading
from datetime import datetime


class Scholars:

    def get_scholars_from_scopus(self, utils, scholars_df, starting_point=0):
        count=0
        print(starting_point)
        # for idx, row in authors_df[authors_df.index >= starting_point].iterrows():
        for row in scholars_df.iterrows():
            count+=1
            if count % 20 == 0:
                utils.write_to_csv(scholars_df,'scholars_data.csv')
                # scholars_df.to_csv('D:\\authors_data.csv')

            # if count==5:
            #     break
            scholar_name=row[1]['scholar name'].replace('\"','').strip()
            author_name_parts=scholar_name.split(' ')
            if len(author_name_parts)<3:
                author_last_name=author_name_parts[0]

            else:
                author_last_name = ' '.join([author_name_parts[0],author_name_parts[1]])
            author_first_name = author_name_parts[-1]
            if len(author_first_name)<3 or len(author_last_name)<3:
                print('skipping for ',scholar_name)
                continue
            try:
                auth_srch = ElsSearch('AUTHLASTNAME('+author_last_name+') And AUTHFIRST('+author_first_name+')', 'author')
                auth_srch.execute(utils.client)
                if len(auth_srch.results)==1 and 'error' in auth_srch.results[0].keys():
                        author_last_name = author_name_parts[0]
                        author_first_name = author_name_parts[-1]
                        auth_srch = ElsSearch(
                            'AUTHLASTNAME(' + author_last_name + ') And AUTHFIRST(' + author_first_name + ')', 'author')
                        auth_srch.execute(utils.client)
                if len(auth_srch.results) == 1 and 'error' in auth_srch.results[0].keys():
                    print('empty search results for ', scholar_name)
                    continue
                print("auth_srch has", len(auth_srch.results), "results for ", scholar_name)
                df=auth_srch.results_df
                affil=''
                subject_area_str=''
                subject_area_pub_counts_str=''
                if 'orcid' in df.columns:
                    author_id = df.loc[df['orcid'].isna() == False, "dc:identifier"][0]
                    author_id = author_id.split(':')[1]
                    try:
                        affil = df['affiliation-current'][0]['affiliation-name']
                        subject_area=df['subject-area'][0]
                        if isinstance(subject_area, dict):
                            subject_area_str = subject_area['@abbrev']
                            subject_area_pub_counts_str = subject_area['@frequency']
                        else:
                            subject_area_str = ';'.join(d['@abbrev'] for d in subject_area)
                            subject_area_pub_counts_str = ';'.join(d['@frequency'] for d in subject_area)
                    except Exception as ex:
                        print('exception {} for {}, ignoring missing fields'.format(ex, scholar_name))

                    my_auth = ElsAuthor(author_id=author_id)
                    # Read author data, then write to disk
                    if my_auth.read_metrics(utils.client):
                        h_index=my_auth.data['h-index']
                        cited_by = my_auth.data['coredata']['cited-by-count']
                        doc_count = my_auth.data['coredata']['document-count']
                        if doc_count == 1:
                            continue
                        print("author {} h index: {} ".format(scholar_name, h_index))
                        scholars_df.loc[scholars_df['scholar name'] == scholar_name, ['author-id', 'h-index', 'affil', 'doc_count',
                                                                          'cited_by', 'subject_area_str',
                                                                          'subject_area_pub_counts_str']] = [
                            author_id, h_index, affil, doc_count, cited_by, subject_area_str,
                            subject_area_pub_counts_str]

                    else:
                        print("Read author failed.")
                elif len(auth_srch.results)==1:
                    author_id = df["dc:identifier"][0]
                    author_id = author_id.split(':')[1]

                    try:
                        affil = df['affiliation-current'][0]['affiliation-name']
                        subject_area = df['subject-area'][0]
                        if isinstance (subject_area,dict):
                            subject_area_str = subject_area['@abbrev']
                            subject_area_pub_counts_str = subject_area['@frequency']
                        else:
                            subject_area_str = ';'.join(d['@abbrev'] for d in df['subject-area'][0])
                            subject_area_pub_counts_str = ';'.join(d['@frequency'] for d in df['subject-area'][0])
                    except Exception as ex:
                        print('exception {} for {}, ignoring missing fields'.format(ex, scholar_name))

                    my_auth = ElsAuthor(author_id=author_id)
                    # Read author data, then write to disk
                    if my_auth.read_metrics(utils.client):
                        h_index = my_auth.data['h-index']
                        cited_by = my_auth.data['coredata']['cited-by-count']
                        doc_count = my_auth.data['coredata']['document-count']
                        if doc_count==1:
                            continue
                        print("author {} h index: {} ".format(scholar_name, h_index))
                        scholars_df.loc[scholars_df['scholar name'] == scholar_name, ['author-id', 'h-index', 'affil', 'doc_count',
                                                                          'cited_by', 'subject_area_str',
                                                                          'subject_area_pub_counts_str']] = [
                            author_id, h_index, affil, doc_count, cited_by, subject_area_str,
                            subject_area_pub_counts_str]

                    else:
                        print("Read author failed.")
                else:
                    for auth_item in df.iterrows():
                        subject_area = auth_item[1]['subject-area']

                        if isinstance(subject_area, dict):
                            subject_area_str=subject_area['@abbrev']
                            subject_area_pub_counts_str = subject_area['@frequency']
                        else:
                            subject_area_str=';'.join(d['@abbrev'] for d in subject_area)
                            subject_area_pub_counts_str = ';'.join(d['@frequency'] for d in subject_area)
                        if subject_area_str.count('COMP')>0:
                            author_id=auth_item[1]['dc:identifier']
                            author_id = author_id.split(':')[1]
                            affil = auth_item[1]['affiliation-current']['affiliation-name']

                            my_auth = ElsAuthor(author_id=author_id)
                            # Read author data, then write to disk
                            if my_auth.read_metrics(utils.client):
                                h_index = my_auth.data['h-index']
                                cited_by=my_auth.data['coredata']['cited-by-count']
                                doc_count=my_auth.data['coredata']['document-count']
                                if doc_count == 1:
                                    continue
                                print("author {} h index: {} ".format(scholar_name, h_index))
                                scholars_df.loc[
                                    scholars_df['scholar name'] == scholar_name, ['author-id', 'h-index', 'affil', 'doc_count','cited_by', 'subject_area_str','subject_area_pub_counts_str']] = [
                                    author_id, h_index, affil, doc_count,cited_by, subject_area_str, subject_area_pub_counts_str]
                                break
                            else:
                                print("Read author failed.")

            except Exception as e:
                print('exception {} for {}'.format(e,scholar_name))
        return scholars_df

    def get_scholars_papers(self, utils, scholars_df):
        for row in scholars_df.iterrows():
            scholar_name = row[1]['scholar name'].replace('\"', '').strip()
            scholar_id=str(row[1]['author-id'])
            author_name_parts = scholar_name.split(' ')
            if len(author_name_parts) < 3:
                author_last_name = author_name_parts[0]

            else:
                author_last_name = ' '.join([author_name_parts[0], author_name_parts[1]])
            author_first_name = author_name_parts[-1]
            try:
                doc_srch = ElsSearch('AFFIL(Bar-Ilan University) AND  AU-ID('+scholar_id+')',
                                      'scopus')
                doc_srch.execute(utils.client, get_all=True)
                res_df=doc_srch.results_df[['dc:title','dc:identifier','prism:doi','subtypeDescription',
                                            'prism:publicationName','prism:issn','prism:isbn','prism:coverDate','citedby-count']]
                utils.write_to_csv(res_df,scholar_name+'_papers.csv')
                print("for scholar ", scholar_name ," doc_srch has", len(doc_srch.results), "results.")
            except Exception as e:
                print('exception {} for {}'.format(e,scholar_name))



if __name__ == '__main__':
    utils=Utils()
    scholars = Scholars()

    scholars_list_df=utils.load_csv_data_to_df('scholars_list.csv')
    # scholars_list=scholars_list.replace('[','').replace(']','')
    # print(authors_list)
    # scholars_list_df=pd.DataFrame(scholars_list.split('\n'), columns=['scholar name'])

    scholars_list_df['author-id']=''
    scholars_list_df['h-index']=-1
    scholars_list_df['cited_by']=-1

    scholars_list_df['doc_count']=-1
    scholars_list_df['affil']=''
    scholars_list_df['subject_area_str']=''
    scholars_list_df['subject_area_pub_counts_str']=''


    # print(authors_list_df)
    print(datetime.now())
    print(scholars_list_df.head(500))
    print(len(scholars_list_df))
    # exit(0)

    for i in range(0,1):
        scholars.get_scholars_from_scopus(utils, scholars_list_df)
        utils.write_to_csv(scholars_list_df, r'scholars_data.csv')
    #     scholars_list_df=utils.load_csv_data_to_df('scholars_data_1.csv')
    #     scholars.get_scholars_papers(utils, scholars_list_df)
        # t.start()
    # t2.start()
    #     t.join()
    # t2.join()

    print(scholars_list_df.head(500))
    print(datetime.now())