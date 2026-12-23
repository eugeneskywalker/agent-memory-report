"""Графики для парных результатов и хода эксперимента."""
import matplotlib.pyplot as plt
import numpy as np

INK, MUTE, LINE, ACCENT = "#191a1a", "#535559", "#dbdcdc", "#ab235b"


def style(ax):
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTE, length=0, pad=6, labelsize=10)
    ax.spines[:].set_visible(False)
    ax.grid(axis="x", color=LINE, linewidth=.7)


def finish(fig, name):
    fig.savefig(name, dpi=165, bbox_inches="tight", pad_inches=.22, facecolor="white")
    plt.close(fig)


def final(pairs, name):
    rows = pairs.query("G == 'G17'").set_index("ref").loc[["E","W","F17","A","S17","C"]]
    fig, ax = plt.subplots(figsize=(9.5,3.6))
    style(ax)
    y = np.arange(len(rows))
    ax.barh(y, rows.wins, color=ACCENT, height=.45)
    ax.barh(y, -rows.losses, color=MUTE, height=.45)
    ax.axvline(0, color=INK, lw=.9)
    ax.set(yticks=y, yticklabels=["Без слоя E","Отбеливание W","Заморозка F","Лексика A",
                                "Перестановка S","Текущий центр C"],xlim=(-12,24), xticks=[])
    ax.invert_yaxis()
    ax.set_title("Что изменил обученный поиск на 100 вопросах NLU", loc="left", pad=35,
                 fontsize=14, fontweight="bold", color=INK)
    for pos, text, color in [(-1,"Потери",MUTE),(1,"Исправления",ACCENT),(23.5,"Баланс",INK)]:
        ax.text(pos,-.8,text,color=color,ha="left" if pos==1 else "right",fontsize=10)
    for i,r in enumerate(rows.itertuples()):
        ax.text(-r.losses-.45,i,str(r.losses),va="center",ha="right",color=MUTE)
        ax.text(r.wins+.45,i,str(r.wins),va="center",color=ACCENT)
        ax.text(23.5,i,f"{int(r.pp):+d}" if r.pp else "0",va="center",ha="right",fontweight="bold")
    fig.text(.125,.005,"Каждая строка сравнивает G17 с указанным методом. Первичная проверка только против E.",
             fontsize=9, color=MUTE)
    finish(fig,name)


def stream(blocks, name):
    fig, axes = plt.subplots(1,2,figsize=(10,3.65),sharey=False)
    for ax,key,label in zip(axes,["E","F17"],["Без обучения","Заморозка после блока 13"]):
        x=blocks.query("G=='G17' and ref==@key and block>=14").sort_values("block")
        count = (x.wins-x.losses).cumsum()
        ax.bar(x.block, count, width=.72, color=ACCENT if key=="E" else MUTE)
        ax.set_title(label,loc="left",pad=10,color=INK,fontsize=11)
        ax.set_xticks([14,16,18,20,22,24,26,27])
        ax.spines[:].set_visible(False)
        ax.grid(axis="y",color=LINE, lw=.7)
        ax.set_axisbelow(True)
        ax.axhline(0,color=INK,lw=.8)
        ax.tick_params(length=0,labelsize=9,colors=MUTE)
        ax.set_xlabel("Номер блока", fontsize=9,color=MUTE)
        ax.margins(y=.18)
        ax.text(27,count.iloc[-1],f" +{count.iloc[-1]}", va="bottom",ha="center",fontweight="bold")
    fig.suptitle("Накопленная разница верных ответов G17 на истории",x=.125,ha="left",y=1.1,
                 color=INK,fontsize=14,fontweight="bold")
    fig.text(.125,-.09,"Прогноз предшествует обновлению. На графиках разные шкалы. В блоке 14 G17 и F17 совпадают.",
             color=MUTE,fontsize=9)
    finish(fig,name)
