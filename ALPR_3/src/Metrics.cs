// Сводка сохранённого эксперимента. Для распознавания файла не нужна.
using System;
using System.IO;
using System.Collections.Generic;
using System.Web.Script.Serialization;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using System.Windows.Input;
using Map = System.Collections.Generic.Dictionary<string,object>;

internal static class Metrics {
    static SolidColorBrush BrushOf(string value) {
        return (SolidColorBrush)new BrushConverter().ConvertFromString(value);
    }
    static TextBlock Line(string value, double size, bool bold, string ink) {
        return new TextBlock { Text=value, FontSize=size, TextWrapping=TextWrapping.Wrap,
            FontWeight=bold ? FontWeights.SemiBold : FontWeights.Normal, Foreground=BrushOf(ink),
            VerticalAlignment=VerticalAlignment.Center };
    }
    static string Format(Map data, string key) {
        if(data[key]==null) return "—";
        double v=Convert.ToDouble(data[key]);
        string f="0";
        if(key=="f1" || key=="mean_iou")f="0.000";
        if(key=="precision" || key=="recall" || key=="coverage" || key.StartsWith("cer"))f="0.00 %";
        return v.ToString(f,System.Globalization.CultureInfo.GetCultureInfo("ru-RU"));
    }
    static void AddRow(StackPanel body,int i,params string[] values) {
        var grid=new Grid { Background=BrushOf(i==0?"#EDF3F9":i%2==1?"#FFFFFF":"#F6F9FC") };
        foreach(double w in new double[]{2.1,1,1.15})
            grid.ColumnDefinitions.Add(new ColumnDefinition{Width=new GridLength(w,GridUnitType.Star)});
        for(int j=0;j<3;j++) {
            var t=Line(values[j],14,i==0 || j==1,j==1?"#114DB5":"#20374C");
            t.Margin=new Thickness(12,6,12,6);
            if(j>0)t.TextAlignment=TextAlignment.Right;
            Grid.SetColumn(t,j);
            grid.Children.Add(t);
        }
        body.Children.Add(grid);
    }
    public static string Report(string engine) {
        return engine=="baseline"?"report/baseline/summary.json":"report/summary.json";
    }
    public static string EngineLabel(string engine) {
        return engine=="baseline"?"EasyOCR · исходный":"EasyOCR · номера РФ";
    }
    public static Window Create(Window owner,string root,string engine) {
        string path=Path.Combine(root,Report(engine));
        string name=EngineLabel(engine);
        var data=new JavaScriptSerializer().Deserialize<Map>(File.ReadAllText(path));
        var w=new Window {Owner=owner,Title="ALPR 3.0 — Результаты эксперимента · "+name,
            FontFamily=owner.FontFamily,Background=Brushes.White,
            Width=Math.Min(730,SystemParameters.WorkArea.Width-18),
            Height=Math.Min(685,SystemParameters.WorkArea.Height-20),
            MinWidth=480,MinHeight=360,WindowStartupLocation=WindowStartupLocation.CenterOwner };
        var body=new StackPanel{Margin=new Thickness(26,20,26,22)};
        var head=Line("Качество распознавания · "+name,22,true,"#162C44");
        body.Children.Add(head);
        var selector=new ComboBox{FontSize=15,Padding=new Thickness(10,6,8,6),
                                   Margin=new Thickness(0,14,0,14)};
        var ids=new List<string>();
        foreach(string[] entry in new string[][] {
            new[]{"newtest","Основная контрольная серия"},
            new[]{"test","Серия для настройки"}, new[]{"road","Настройка · AUTO.RIA"},
            new[]{"extra","Настройка · Wikimedia Commons"}, new[]{"blind","Дополнительная проверка"},
            new[]{"dated","Снимки декабря 2026 года"}, new[]{"demo","Демонстрационные примеры"}}) {
            if(!data.ContainsKey(entry[0]))continue;
            var current=(Map)data[entry[0]];
            ids.Add(entry[0]);
            selector.Items.Add(entry[1]+"   ·   "+current["n"]);
        }
        if(ids.Count==0) throw new InvalidDataException("Нет результатов измерений.");
        body.Children.Add(selector);
        var panel=new StackPanel();
        body.Children.Add(panel);
        var note=Line("",13,false,"#435E79");
        note.Margin=new Thickness(0,14,0,0);
        body.Children.Add(note);
        selector.SelectionChanged+=delegate {
            int k=selector.SelectedIndex;
            if(k<0)return;
            var next=(Map)data[ids[k]];
            var goals=(Map)next["targets"];
            panel.Children.Clear();
            AddRow(panel,0,"Показатель","Результат","Ориентир");
            foreach(string[] item in new string[][] {
              new[]{"tp","Номер совпал полностью"},new[]{"substitutions","Ошибочная строка"},
              new[]{"rejected_pos","Отказ"},new[]{"coverage","Доля выданных ответов"},
              new[]{"precision","Точность (Precision)"},new[]{"recall","Полнота (Recall)"},
              new[]{"f1","F1"},new[]{"cer_all","CER с учётом отказов"},
              new[]{"cer_issued","CER среди ответов"},new[]{"mean_iou","Средний IoU таблички"}}) {
                string key=item[0];
                string goal=goals.ContainsKey(key)?(key=="cer_all"?"≤ ":"≥ ")+Format(goals,key):"—";
                AddRow(panel,panel.Children.Count,item[1],Format(next,key),goal);
            }
            note.Text="На каждом снимке проверяем номер крупнейшей найденной машины вместе с регионом. Чем ниже CER, тем меньше ошибок в символах.\n\n"+
              (ids[k]=="newtest"?"Эти фотографии не использовались для настройки распознавателя.":
               ids[k]=="test" || ids[k]=="road" || ids[k]=="extra" || ids[k]=="demo"?
               "Эти фотографии использовались при разработке. Для оценки на новых данных выберите основную контрольную серию.":
               "Здесь показаны результаты сохранённого эксперимента. Открытые в приложении фотографии в эту статистику не входят.");
        };
        selector.SelectedIndex=0;
        w.Content=new ScrollViewer{Content=body,Background=Brushes.White,VerticalScrollBarVisibility=ScrollBarVisibility.Auto};
        w.KeyDown+=delegate(object o,KeyEventArgs e){if(e.Key==Key.Escape)w.Close();};
        return w;
    }
}

