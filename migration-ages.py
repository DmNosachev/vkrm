import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

file_path = 'data/TAB1212_en.csv'

# из-за большого размера датасета (~1 ГБ) загружаем только первые 50905 строк, исключая колонку region 
df = pd.read_csv(
   file_path,
   sep=',',
   quotechar='"',
   nrows=50904,
   usecols=['age', 'sex', 'year', 'observations', 'Migration']
)

df['age'] = df['age'].str.replace('100+ years', '100')
df['age'] = df['age'].str.replace(r'\s*years?\s*', '', regex=True).astype(int)

df['year'] = df['year'].astype('int16')

df['Migration'] = df['Migration'].astype(int)

def get_age_group(age):
   if age == 100:
       return '100+'
   else:
       # диапазоны
       group_start = (age // 5) * 5
       group_end = group_start + 4
       return f'{group_start}-{group_end}'

df['age_group'] = df['age'].apply(get_age_group)

filtered_df = df[
   (df['observations'] == 'Inmigrations') &
   (df['age_group'].isin(['15-19', '20-24', '25-29', '30-34', '35-39', '40-44']))
]

grouped_data = filtered_df.groupby(['year', 'sex', 'age_group'])['Migration'].sum().reset_index()

grouped_data.to_csv('grouped_inmigration_data.csv', index=False)

plt.figure(figsize=(14, 8))
sns.lineplot(
   data=grouped_data,
   x='year',
   y='Migration',
   hue='age_group',
   style='sex',
   markers=True,
   dashes=False,
   palette='tab10'
)

#plt.title('Динамика иммиграции (Inmigrations) по годам, полу и возрастным группам', fontsize=16)
plt.xlabel('Год', fontsize=12)
plt.ylabel('Количество иммигрантов', fontsize=12)
plt.legend(title='Возрастная группа и пол', fontsize=10)
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('inmigration_ages.pdf')
