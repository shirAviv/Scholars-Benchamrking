from openai import OpenAI
import requests
from utils import Utils
import pandas as pd


class ChatGPT:
        def __init__(self):
            self.client=OpenAI(api_key=utils.chatApiKey)
            self.key=utils.chatApiKey



        def get_i10(self):
            name='ariel rosenfeld'
            prompt = "Can you retrieve the i10 index, year of first publication, and the number of citations for the most cited paper for the following researcher ? " + name + ". provide the best answer you can even if it is not accurate. i will verify all responses manually."
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.key}"
            }

            payload = {
                "model": "gpt-4o",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": prompt
                            }
                        ]
                    }
                ],
                "max_tokens": 300
            }

            response = requests.post("https://api.openai.com/v1/chat/completions", headers=headers, json=payload)
            response_data = response.json()
            peers = response_data['choices'][0]['message']['content'] if response_data['choices'] else ''
            print(peers)
            return peers

        def get_benchmarks(self, name, affil, country, age, topics):
            # prompt="For the researcher "+ name+ " from "+affil+", which 10 researchers would you consider to be appropriate benchmarks? Along with other factors which you consider releveant, also consider the following factors in your response: academic age, topics of research, gender and country of primary affiliation. Provide only the full names and current affiliation without numbering. Make sure that this is the benchmarks' primary affiliation. If a name already appears in the list do not repeat it. Separate the full name and the affiliation using ;. Following another ;  shortly explain in one sentence why a certain benchmark has been selected. If you are not able to find benchmarks for any reason, please return the text ERROR: and describe in one sentence the problem."
            prompt="For the researcher "+ name+ " from "+affil+", which 10 researchers would you consider to be appropriate benchmarks? Provide the full names and current affiliation without numbering. Make sure that this is the benchmarks' primary affiliation. If a name already appears in the list do not repeat it. Separate the full name and the affiliation using ;. Following another ;  shortly explain in one sentence why a certain benchmark has been selected. If you are not able to find benchmarks for any reason, please return the text ERROR: and describe in one sentence the problem."

            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.key}"
            }

            payload = {
                "model": "gpt-4.1",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": prompt
                            }
                        ]
                    }
                ],
                "max_tokens": 400
            }

            response = requests.post("https://api.openai.com/v1/chat/completions", headers=headers, json=payload)
            response_data = response.json()
            peers = response_data['choices'][0]['message']['content'] if response_data['choices'] else ''
            print(peers)
            return peers

        def extract_topics(self,text):
            # Split by semicolon; each part is "Topic Name:score"
            parts = text.split(';')
            topics = []
            for part in parts:
                # Split by colon and keep only the topic name (the first element)
                topic = part.split(':')[0].strip()
                if topic:
                    topics.append(topic)
            return ', '.join(topics)

if __name__ == '__main__':
    utils=Utils()
    chatgpt=ChatGPT()
    scholars_df = utils.load_csv_data_to_df('sample.csv')
    scholars_df['clean_topics'] = scholars_df['topics'].apply(chatgpt.extract_topics)

    scholars_df['topics_list'] = scholars_df['clean_topics'].fillna('').apply(
        lambda x: [t.strip() for t in x.split(',') if t.strip()])

    # claude.add_age_to_sample(scholars_df)
    scholars_df['peer1'] = ''
    scholars_df['peer1_count'] = 0
    scholars_df['peer2'] = ''
    scholars_df['peer2_count'] = 0
    scholars_df['peer3'] = ''
    scholars_df['peer3_count'] = 0
    scholars_df['peer4'] = ''
    scholars_df['peer4_count'] = 0
    scholars_df['peer5'] = ''
    scholars_df['peer5_count'] = 0
    scholars_df['peer6'] = ''
    scholars_df['peer6_count'] = 0
    scholars_df['peer7'] = ''
    scholars_df['peer7_count'] = 0
    scholars_df['peer8'] = ''
    scholars_df['peer8_count'] = 0
    scholars_df['peer9'] = ''
    scholars_df['peer9_count'] = 0
    scholars_df['peer10'] = 0
    scholars_df['peer10_count'] = 0
    scholars_df['error1'] = ''
    scholars_df['error2'] = ''
    scholars_df['error3'] = ''
    scholars_df['error4'] = ''
    scholars_df['error5'] = ''

    scholars_count = 0

    for row in scholars_df.iterrows():
        scholars_count += 1
        if scholars_count % 50 == 0:
            utils.write_to_csv(scholars_df, 'sample_with_chat_orig.csv')
        scholar_name = row[1]['scholar_name'].replace('\"', '').strip()
        affiliation = row[1]['institute'].replace('\"', '').strip()
        country = row[1]['country_name'].replace('\"', '').strip()
        academic_age = row[1]['academic_age'].replace('\"', '').strip()
        scholar_topics = ';'.join(set(row[1]['topics_list'][0:3]))
        peers_dict = dict()
        print("scholar: " + scholar_name)
        for i in range(5):
            msg=chatgpt.get_benchmarks(scholar_name,affiliation, country, academic_age, scholar_topics)
            # print(msg.content)
            if msg.startswith('ERROR:'):
                scholars_df.loc[scholars_df['scholar_name'] == scholar_name, 'error' + str(i+1)] = msg
                continue
            benchmark_peers=msg.split('\n')
            for peer in benchmark_peers:
                peer=peer.split('.')
                if len(peer)>1:
                    peer=peer[1].strip()
                else:
                    peer=peer[0].strip()
                if not peer in peers_dict.keys():
                    peer_name=peer.split('-')[0].strip()
                    peer_last_name=peer_name
                    peer_name_parts=peer_name.split(' ')
                    if len(peer_name_parts)>1:
                        peer_last_name=peer_name_parts[1]
                    found=False
                    for key, value in peers_dict.items():  # iter on both keys and values
                        if key.find(peer_last_name)>-1:
                            peers_dict[key] += 1
                            found=True
                            break
                    if not found:
                        peers_dict[peer]=1
                else:
                    peers_dict[peer] += 1
        peers_dict = {key: value for key, value in sorted(peers_dict.items(),
                                                          key=lambda item: item[1], reverse=True)}
        print(scholar_name)
        print(peers_dict)
        count=1
        for k,v in peers_dict.items():
            if count==11:
                break
            scholars_df.loc[scholars_df['scholar_name']==scholar_name,'peer'+str(count)]=k
            scholars_df.loc[scholars_df['scholar_name'] == scholar_name, 'peer' + str(count)+"_count"] = v
            count+=1
        # pd.set_option('display.max_columns', None)
        print(scholars_df)
        utils.write_to_csv(scholars_df,'sample_with_chat_orig.csv')
