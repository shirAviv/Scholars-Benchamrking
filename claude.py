import anthropic
from utils import Utils
import pandas as pd


class Claude:
    def __init__(self):

        self.client = anthropic.Anthropic(
        # defaults to os.environ.get("ANTHROPIC_API_KEY")
        api_key=utils.claudeKey,
        )

    def get_all_data(self):
        df_scholars = utils.load_csv_data_to_df('sample_with_claude.csv')
        for row in df_scholars.iterrows():
            scholar_name=row[1]['scholar_name']
            self.get_i10(scholar_name)

    def get_i10(self ,name):
        prompt = "based only this site https://www.adscientificindex.com/, can you retrieve the i10 index, year of first publication, and the number of citations for the most cited paper for the following researcher ? "+ name+"from Bar-Ilan university. provide the  answer  in numbers, even if it is not accurate. i will verify all responses. please return 3 numbers in this order: i10, year of first publication, number of citations for most cited paper. sepaarate the numbers by a comma. provide nothing else afterwards"
        message = self.client.messages.create(
            model="claude-3-5-sonnet-20241022",
            max_tokens=1024,
            messages=[
                {"role": "user", "content": prompt}
            ]
        )
        print(name+" "+message.content[0].text)
        return message

    def get_benchmarks_performance(self, name, affil):
        prompt="I am evaluating the performance of the researcher " +name+" from "+affil+" compared to similar peers. Provide ten suitable scholars. Do not provide "+name+" as one of the scholars. Provide only the full names and current affiliation without explanations and numbering. separate the full name from the institute using ;. if a name already appears in the list do not repeat it."
        message = self.client.messages.create(
        model="claude-3-5-sonnet-20241022",
        max_tokens=1024,
        messages=[
            {"role": "user", "content": prompt}
            ]
        )
        return message

    def get_benchmarks(self, name, affil, age, topics):
        # prompt="For the researcher "+ name+ " from "+affil+", which 10 researchers would you consider to be appropriate benchmarks? Along with other factors which you consider releveant, also consider the following factors in your response: academic age, topics of research, gender and country of primary affiliation. Provide only the full names and current affiliation without numbering. Make sure that this is the benchmarks' primary affiliation. If a name already appears in the list do not repeat it. Separate the full name and the affiliation using ;. Following another ;  shortly explain in one sentence why a certain benchmark has been selected. If you are not able to find benchmarks for any reason, please return the text ERROR: and describe in one sentence the problem."
        # prompt = "For the researcher " + name + " from " + affil + ", which 10 researchers would you consider to be appropriate benchmarks? Provide only the full names and current affiliation without numbering. Make sure that this is the benchmarks' primary affiliation. If a name already appears in the list do not repeat it. Separate the full name and the affiliation using ;. Following another ;  shortly explain in one sentence why a certain benchmark has been selected. If you are not able to find benchmarks for any reason, please return the text ERROR: and describe in one sentence the problem."

        prompt="For the researcher "+ name+ " from "+affil+" ,with an academic age of: "+age+", and the following subset of research topics-"+topics+", which 10 researchers would you consider to be appropriate benchmarks? Along with other factors which you consider relevant, also consider the following factors in your response: similar academic age, similar topics of research, gender and country. "+name+" should not be listed in the list of benchmarks.Your response should contain only the full names, current affiliation and short explanation in one sentence why a certain benchmark has been selected. No numbering. separate the full name from the institute using ;. also separate the the institute and the one sentence explanation using ;. Make sure that this is the benchmarks' primary affiliation. If a name already appears in the list do not repeat it. if you are not able to find benchmarks for any reason, please return the text ERROR: and describe in one sentence the problem"
        # print(prompt)
        message = self.client.messages.create(
        model="claude-3-7-sonnet-latest",
        max_tokens=400,
        messages=[
            {"role": "user", "content": prompt }
            ]
        )
        print(message)

        return message

    def get_benchmarks_prize(self):
        message = self.client.messages.create(
        model="claude-3-5-sonnet-20241022",
        max_tokens=1024,
        messages=[
            {"role": "user", "content": "You are a part of an academic prize and recognition committee. For the researcher -- Ariel Rosenfeld from Bar Ilan University, which 10 researchers would you consider to be appropriate benchmarks for this purpose? Provide only the full names and current affiliation without explanations and numbering. if a name already appears in the list do not repeat it."}
            ]
        )
        return message

    def get_benchmarks_carrer_decision(self):
        message = self.client.messages.create(
        model="claude-3-5-sonnet-20241022",
        max_tokens=1024,
        messages=[
            {"role": "user", "content": "You are assisting researchers in planning their career decisions. For the researcher -- Ariel Rosenfeld from Bar Ilan University, which 10 researchers would you consider to be appropriate benchmarks for this purpose? Provide only the full names and current affiliation without explanations and numbering. if a name already appears in the list do not repeat it."}
            ]
        )
        return message


    def add_age_to_sample(self, sample_df):
        full_df=utils.load_csv_data_to_df('scholars_data_clean_with_age.csv')
        sample_df = sample_df.merge(full_df[['id', 'academic_age']], on='id', how='left')
        utils.write_to_csv(sample_df,'sample_with_age.csv')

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

    claude=Claude()
    scholars_df=utils.load_csv_data_to_df('sample.csv')
    scholars_df['clean_topics'] = scholars_df['topics'].apply(claude.extract_topics)

    scholars_df['topics_list'] = scholars_df['clean_topics'].fillna('').apply(lambda x: [t.strip() for t in x.split(',') if t.strip()])

    # claude.add_age_to_sample(scholars_df)
    scholars_df['peer1']=''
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

    scholars_count=0
    for row in scholars_df.iterrows():
        scholars_count+=1
        # if scholars_count<=350:
        #     continue
        if scholars_count%10==0:
            utils.write_to_csv(scholars_df, 'sample_with_claude_complete.csv')
        scholar_name = row[1]['scholar_name'].replace('\"', '').strip()
        affiliation= row[1]['institute'].replace('\"', '').strip()
        country=row[1]['country_name'].replace('\"', '').strip()
        academic_age=row[1]['academic_age'].replace('\"', '').strip()
        scholar_topics=';'.join(set(row[1]['topics_list'][0:10]))
        peers_dict = dict()
        print("scholar: "+scholar_name)
        for i in range(5):
            msg=claude.get_benchmarks(scholar_name,affiliation, academic_age, scholar_topics)
            msg=msg.content[0].text
            if msg.startswith('ERROR:'):
                scholars_df.loc[scholars_df['scholar_name'] == scholar_name, 'error' + str(i + 1)] = msg
                continue
            # print(msg.content)
            benchmark_peers=msg.split('\n')
            for peer in benchmark_peers:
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
        # print(peers_dict)
        count=1
        for k,v in peers_dict.items():
            if count==11:
                break
            scholars_df.loc[scholars_df['scholar_name']==scholar_name,'peer'+str(count)]=k
            scholars_df.loc[scholars_df['scholar_name'] == scholar_name, 'peer' + str(count)+"_count"] = v
            count+=1
        # pd.set_option('display.max_columns', None)
        # print(scholars_df)
    utils.write_to_csv(scholars_df,'sample_with_claude_complete.csv')
    '''
    prize_dict=dict()
    for i in range(5):
        msg = claude.get_benchmarks_prize()
        # print(msg.content)
        benchmark_peers = msg.content[0].text.split('\n')
        for peer in benchmark_peers:
            if not peer in prize_dict.keys():
                peer_name = peer.split('-')[0].strip()
                peer_last_name = peer_name.split(' ')[1]
                found = False
                for key, value in prize_dict.items():  # iter on both keys and values
                    if key.find(peer_last_name) > -1:
                        prize_dict[key] += 1
                        found = True
                        break
                if not found:
                    prize_dict[peer] = 1
            else:
                prize_dict[peer]+=1
    prize_dict = {key: value for key, value in sorted(prize_dict.items(),
                    key=lambda item: item[1], reverse=True)}

    print(prize_dict)
    career_dict=dict()
    for i in range(5):
        msg = claude.get_benchmarks_carrer_decision()
        # print(msg.content)
        benchmark_peers = msg.content[0].text.split('\n')
        for peer in benchmark_peers:
            if not peer in career_dict.keys():
                peer_name = peer.split('-')[0].strip()
                peer_last_name = peer_name.split(' ')[1]
                found = False
                for key, value in career_dict.items():  # iter on both keys and values
                    if key.find(peer_last_name) > -1:
                        career_dict[key] += 1
                        found = True
                        break
                if not found:
                    career_dict[peer] = 1
            else:
                career_dict[peer] += 1
    career_dict = {key: value for key, value in sorted(career_dict.items(),
                                                       key=lambda item: item[1], reverse=True)}

    print(career_dict)
'''



