// ALPR Desktop. WPF для Windows x64, .NET Framework 4.8.
using System;
using System.IO;
using System.Text;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using System.Reflection;
using System.Threading.Tasks;
using System.Web.Script.Serialization;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Markup;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using Microsoft.Win32;

using Map = System.Collections.Generic.Dictionary<string,object>;

internal sealed class Recognition : IDisposable {
    static readonly UTF8Encoding Utf8 = new UTF8Encoding(false);
    readonly string folder = AppDomain.CurrentDomain.BaseDirectory;
    readonly JavaScriptSerializer json = new JavaScriptSerializer {MaxJsonLength=180*1024*1024};
    Process process;
    readonly object gate=new object();
    bool closed;

    public sealed class Result {
        public BitmapImage Original, Marked;
        public List<Map> Cars = new List<Map>();
        public List<BitmapImage> Crops = new List<BitmapImage>();
        public int Width, Height, Millis;
        public string Json;
        public byte[] Jpeg;
    }

    static byte[] Unpack(string s) {
        return Convert.FromBase64String(s.Substring(s.IndexOf(',')+1));
    }

    static BitmapImage Bitmap(byte[] data, int maxWidth) {
        using (var stream = new MemoryStream(data)) {
            var img=new BitmapImage();
            img.BeginInit();
            img.CacheOption=BitmapCacheOption.OnLoad;
            if (maxWidth>0) img.DecodePixelWidth=maxWidth;
            img.StreamSource=stream;
            img.EndInit();
            img.Freeze();
            return img;
        }
    }

    Map Read(Process p) {
        string line=p.StandardOutput.ReadLine();
        if (line==null) throw new IOException("Модуль распознавания завершил работу. Проверьте папки runtime и models.");
        Map data=json.Deserialize<Map>(line);
        if(data.ContainsKey("error")) throw new InvalidDataException((string)data["error"]);
        return data;
    }

    Process Connect() {
        lock(gate) {
            if(closed) throw new ObjectDisposedException("ALPR");
            if(process!=null && !process.HasExited) return process;
            if(process!=null) process.Dispose();
            string python=Path.Combine(folder,@"runtime\python.exe");
            if(!File.Exists(python))python=Path.Combine(folder,@".venv\Scripts\python.exe");
            if(!File.Exists(python) || !File.Exists(Path.Combine(folder,"worker.py")))
                throw new FileNotFoundException("Распакуйте архив полностью. Не найдены Python или worker.py.");
            var info=new ProcessStartInfo(python,"-B -X utf8 worker.py") {
                WorkingDirectory=folder, UseShellExecute=false, CreateNoWindow=true,
                RedirectStandardInput=true, RedirectStandardOutput=true, StandardOutputEncoding=Utf8
            };
            process=Process.Start(info);
        }
        try {
            if (!Read(process).ContainsKey("ready")) throw new IOException("Ошибка загрузки моделей.");
            return process;
        } catch { Reset(); throw; }
    }

    public Result Run(string path,string engine) {
        Process p=Connect();
        Map data;
        try {
            var payload=Utf8.GetBytes(json.Serialize(new {path=Path.GetFullPath(path),engine=engine})+"\n");
            p.StandardInput.BaseStream.Write(payload,0,payload.Length);
            p.StandardInput.BaseStream.Flush();
            data=Read(p);
        } catch(InvalidDataException) {throw;}
        catch {Reset();throw;}
        if(!data.ContainsKey("engine") || (string)data["engine"]!=engine)
            throw new InvalidDataException("Ответ не соответствует выбранному распознавателю.");
        Result r=new Result();
        r.Width=(int)data["width"]; r.Height=(int)data["height"]; r.Millis=(int)data["time_ms"];
        int displayWidth=(r.Width>2400 || r.Height>2400) ?
            Math.Max(1, (int)(2400.0*r.Width/Math.Max(r.Width,r.Height))) : 0;
        r.Jpeg=Unpack((string)data["image"]);
        r.Marked=Bitmap(r.Jpeg,displayWidth);
        r.Original=Bitmap(Unpack((string)data["original"]),displayWidth);
        data.Remove("image"); data.Remove("original");
        foreach(object item in (System.Collections.IEnumerable)data["vehicles"]) {
            var car=(Map)item;
            car.Remove("score");
            r.Cars.Add(car);
            var plate=car["plate"] as Map;
            if(plate!=null) plate.Remove("score");
            BitmapImage crop=null;
            if (plate!=null && plate.ContainsKey("crop")) {
                crop=Bitmap(Unpack((string)plate["crop"]),0);
                plate.Remove("crop");
            }
            r.Crops.Add(crop);
        }
        r.Json=json.Serialize(data);
        return r;
    }

    void Reset() {
        lock(gate) {
            var p=process; process=null;
            if(p==null) return;
            try {
                p.StandardInput.Close();
                if(!p.WaitForExit(700)) p.Kill();
            } catch(InvalidOperationException){} catch(IOException){}
            finally {p.Dispose();}
        }
    }
    public void Dispose() {
        lock(gate) closed=true;
        Reset();
    }
}

internal sealed class Desktop {
    readonly Recognition reader=new Recognition();
    readonly Window win;
    readonly string home=AppDomain.CurrentDomain.BaseDirectory;
    readonly List<string> examples=new List<string>();
    readonly List<Button> thumbs=new List<Button>();
    string currentFile="", currentText="", engine="easyocr";
    bool busy=false, closing=false, marked=true;
    int sample=-1, carIndex;
    Recognition.Result current;
    T Get<T>(string id) where T:class {return (T)win.FindName(id);}
    Button Btn(string id){return Get<Button>(id);}
    TextBlock Txt(string id){return Get<TextBlock>(id);}
    void Set(string id, string text){Txt(id).Text=text;}
    void Show(string id,bool yes){Get<UIElement>(id).Visibility=yes?Visibility.Visible:Visibility.Collapsed;}
    static SolidColorBrush ColorOf(string hex) {
        return (SolidColorBrush)new BrushConverter().ConvertFromString(hex);
    }

    [STAThread]
    public static void Main(string[] args) {
        try {
            var app=new Application();
            var view=new Desktop();
            view.win.ContentRendered+=view.Once;
            app.Run(view.win);
        } catch(Exception ex) {
#if CHECK
            File.WriteAllText(CheckPath("smoke-failed.txt"),ex.ToString());
#else
            MessageBox.Show("Не удалось открыть приложение.\n"+ex.GetBaseException().Message,"ALPR",MessageBoxButton.OK,MessageBoxImage.Error);
#endif
        }
    }

    Desktop() {
        using(var stream=Assembly.GetExecutingAssembly().GetManifestResourceStream("Window.xaml"))
            win=(Window)XamlReader.Load(stream);
        win.Width=Math.Min(win.Width,SystemParameters.WorkArea.Width-24);
        win.Height=Math.Min(win.Height,SystemParameters.WorkArea.Height-20);
        if(SystemParameters.WorkArea.Width<920 || SystemParameters.WorkArea.Height<630) {
            win.MinWidth=0; win.MinHeight=0; win.WindowState=WindowState.Maximized;
        }
        win.Closed+=delegate {closing=true; reader.Dispose();};
        win.SizeChanged+=delegate {Show("Tagline",win.ActualWidth>=1060);};
        Btn("EasyOCR").Click+=async delegate {await SwitchEngine("easyocr");};
        Btn("Baseline").Click+=async delegate {await SwitchEngine("baseline");};
        SetEngine("easyocr");
        Btn("OpenFile").Click+=delegate {Open();};
        Btn("ShowMetrics").Click+=delegate {
            try { Metrics.Create(win,home,engine).ShowDialog(); }
            catch(Exception) {MessageBox.Show(win,"Проверьте файл "+Metrics.Report(engine)+" в папке приложения.","Метрики",MessageBoxButton.OK,MessageBoxImage.Warning);}
        };
        Btn("Original").Click+=delegate {Toggle(false);};
        Btn("Marked").Click+=delegate {Toggle(true);};
        Btn("Zoom").Click+=delegate {Zoom();};
        Get<Image>("Photo").MouseLeftButtonUp+=delegate {Zoom();};
        Btn("SaveJpg").Click+=delegate {Save(true);};
        Btn("SaveJson").Click+=delegate {Save(false);};
        Btn("PrevCar").Click+=delegate {SelectCar(carIndex-1);};
        Btn("NextCar").Click+=delegate {SelectCar(carIndex+1);};
        Btn("PrevSample").Click+=delegate {Move(-1);};
        Btn("NextSample").Click+=delegate {Move(1);};
        Btn("Copy").Click+=delegate {
            if(currentText.Length==0)return;
            try {Clipboard.SetText(currentText); Set("Status","Номер скопирован  ·  "+currentText);}
            catch(Exception) {Set("Status","Буфер обмена занят. Повторите копирование.");}
        };
        Get<ScrollViewer>("Strip").PreviewMouseWheel+=delegate(object sender, MouseWheelEventArgs e) {
            var sv=Get<ScrollViewer>("Strip");
            sv.ScrollToHorizontalOffset(sv.HorizontalOffset-e.Delta);
            e.Handled=true;
        };
        win.PreviewKeyDown+=delegate(object sender, KeyEventArgs e) {
            if(busy) return;
            if(e.Key==Key.O && Keyboard.Modifiers==ModifierKeys.Control) {Open();e.Handled=true;}
            if(e.Key==Key.Left || e.Key==Key.Right){Move(e.Key==Key.Left?-1:1);e.Handled=true;}
            if(e.Key==Key.F11){Zoom();e.Handled=true;}
        };
        win.DragOver+=delegate(object sender, DragEventArgs e) {
            e.Effects=(!busy && e.Data.GetDataPresent(DataFormats.FileDrop))?DragDropEffects.Copy:DragDropEffects.None;
            e.Handled=true;
        };
        win.Drop+=async delegate(object sender, DragEventArgs e) {
            string[] paths=e.Data.GetData(DataFormats.FileDrop) as string[];
            if(!busy && paths!=null && paths.Length>0) await Load(paths[0]);
        };
        SetBusy(true);
        Show("Measurements",false);Show("PlateLine",false);Show("Missing",false);
    }

    async void Once(object sender, EventArgs e) {
        win.ContentRendered-=Once;
        BuildGallery();
        busy=false;
#if CHECK
        try {await Smoke();}
        catch(Exception ex) {File.WriteAllText(CheckPath("smoke-failed.txt"),ex.ToString());}
        finally {win.Close();}
#else
        string[] argv=Environment.GetCommandLineArgs();
        if(argv.Length>1) await Load(argv[1]);
        else if(examples.Count>0) await Load(examples[0]);
        else {SetBusy(false);Set("Filename","Выберите фото");Set("Status","Откройте JPG или PNG либо перетащите его в окно.");}
#endif
    }

    void BuildGallery() {
        string dir=Path.Combine(home,"examples");
        if(!Directory.Exists(dir))return;
        var first=new[]{"xmas.jpg","toyota.jpg","pickup.jpg","silver.jpg","petersburg.jpg","golf1.jpg","white.jpg"};
        foreach(string name in first.Concat(Directory.GetFiles(dir,"*.jpg").Select(Path.GetFileName).OrderBy(n=>n)).Distinct()) {
            string path=Path.Combine(dir,name);
            if(!File.Exists(path))continue;
            try {
                var bitmap=new BitmapImage();
                bitmap.BeginInit();bitmap.CacheOption=BitmapCacheOption.OnLoad;
                bitmap.DecodePixelWidth=190;
                try {
                    using (var stream=File.OpenRead(path)) {
                        var decoder=BitmapDecoder.Create(stream,BitmapCreateOptions.DelayCreation,BitmapCacheOption.None);
                        var meta=decoder.Frames[0].Metadata as BitmapMetadata;
                        if(meta!=null) {
                            int dirTag=Convert.ToInt32(meta.GetQuery("/app1/ifd/{ushort=274}"));
                            if(dirTag==6)bitmap.Rotation=Rotation.Rotate90;
                            if(dirTag==8)bitmap.Rotation=Rotation.Rotate270;
                            if(dirTag==3)bitmap.Rotation=Rotation.Rotate180;
                        }
                    }
                } catch(NotSupportedException) { } catch(ArgumentException) { }
                bitmap.UriSource=new Uri(path);bitmap.EndInit();
                var thumb=new Image{Source=bitmap,Stretch=Stretch.UniformToFill,Width=80,Height=50,ClipToBounds=true};
                thumb.Clip=new RectangleGeometry(new Rect(0,0,80,50),4,4);
                var b=new Button{Content=thumb, Padding=new Thickness(2), Background=Brushes.White,
                    ToolTip=name, BorderThickness=new Thickness(2), BorderBrush=Brushes.Transparent,
                    Margin=new Thickness(0,0,6,0),VerticalAlignment=VerticalAlignment.Center};
                string captured=path;
                b.Click+=async delegate{await Load(captured);};
                Get<StackPanel>("Gallery").Children.Add(b);
                examples.Add(path);thumbs.Add(b);
            } catch(Exception) {continue;}
        }
    }

    async void Move(int dir) {
        if(busy||examples.Count==0)return;
        int n=(sample<0?0:(sample+dir+examples.Count)%examples.Count);
        await Load(examples[n]);
    }

    async void Open() {
        if(busy)return;
        var dlg=new OpenFileDialog{Title="Открыть фотографию",Filter="Фотографии (*.jpg, *.jpeg, *.png)|*.jpg;*.jpeg;*.png",CheckFileExists=true};
        if(dlg.ShowDialog(win)==true)await Load(dlg.FileName);
    }

    void SetEngine(string value) {
        engine=value;
        bool easy=engine=="easyocr";
        foreach(string key in new[]{"EasyOCR","Baseline"}) {
            bool selected=(key=="EasyOCR")==easy;
            Btn(key).Background=selected?Brushes.White:Brushes.Transparent;
            Btn(key).Foreground=ColorOf(selected?"#155AD4":"#5A6D82");
        }
        Set("Models","YOLOv8n  ·  YOLOv9-t  ·  "+Metrics.EngineLabel(engine));
        Show("ScoreLine",easy);
        Txt("Votes").ToolTip=easy?"Число совпадающих результатов при обработке вариантов изображения.":
            "Меньшее из двух чисел совпадений для основной части и региона.";
    }

    async Task SwitchEngine(string value) {
        if(busy || closing || engine==value)return;
        var oldResult=current;
        string previous=engine;
        SetEngine(value);
        if(currentFile.Length==0)return;
        await Load(currentFile,true);
        if(!closing && oldResult!=null && ReferenceEquals(current,oldResult))
            SetEngine(previous);
    }

    void SetBusy(bool value) {
        busy=value;
        bool active=!busy && current!=null;
        Show("Loader",busy);
        Get<Border>("ResultPanel").Opacity=busy && current!=null?0.35:1;
        Btn("EasyOCR").IsEnabled=Btn("Baseline").IsEnabled=!busy;
        Btn("OpenFile").IsEnabled=!busy;
        Get<StackPanel>("Gallery").IsEnabled=!busy;
        Btn("PrevSample").IsEnabled=Btn("NextSample").IsEnabled=(!busy && examples.Count>1);
        foreach (var key in new[]{"Original","Marked","Zoom","SaveJpg","SaveJson"}) Btn(key).IsEnabled=active;
        Btn("PrevCar").IsEnabled=active && carIndex>0;
        Btn("NextCar").IsEnabled=active && carIndex<current.Cars.Count-1;
        Btn("Copy").IsEnabled=active && currentText.Length>0;
        Get<System.Windows.Shapes.Ellipse>("StateDot").Fill=ColorOf(busy?"#E4A830":"#168564");
        if(busy)Set("Status","Обработка на этом компьютере…");
    }

    async Task Load(string path,bool switching=false) {
        if(busy||closing)return;
        if(current==null)currentFile=path;
        SetBusy(true);
        if(switching)Get<Border>("ResultPanel").Visibility=Visibility.Hidden;
        Set("LoadText",current==null?"Загрузка и распознавание…":"Распознавание…");
        try {
            var result=await Task.Run(()=>reader.Run(path,engine));
            if(closing)return;
            current=result; currentFile=path; sample=examples.IndexOf(path);
            Set("Filename",Path.GetFileName(path));Txt("Filename").ToolTip=path;
            Set("Resolution",current.Width+" × "+current.Height+" пикс.");
            Toggle(true);
            SelectCar(switching?carIndex:0);
            Set("Status","Готово   ·   "+current.Millis+" мс   ·   Перетащите фото в окно или нажмите Ctrl+O");
            for(int i=0;i<thumbs.Count;i++)thumbs[i].BorderBrush=i==sample?ColorOf("#155AD4"):Brushes.Transparent;
            if(sample>=0)thumbs[sample].BringIntoView();
        } catch(Exception ex) {
            if(closing)return;
            if(current==null)Set("Filename","Выберите фотографию");
            Set("Status","Ошибка обработки. Повторите выбор файла.");
            string msg=ex.GetBaseException().Message;
#if CHECK
            File.AppendAllText(CheckPath("smoke-errors.txt"),msg+"\n");
#else
            MessageBox.Show(win,msg,"ALPR",MessageBoxButton.OK,MessageBoxImage.Warning);
#endif
        } finally {
            if(!closing) {
                Show("ResultPanel",true);
                SetBusy(false);
            }
        }
    }

    void Toggle(bool wantMarked) {
        if(current==null)return;
        marked=wantMarked;
        Get<Image>("Photo").Source=marked?current.Marked:current.Original;
        foreach(string key in new[]{"Marked","Original"}){
            bool chosen=(key=="Marked")==marked;
            Btn(key).Foreground=ColorOf(chosen?"#155AD4":"#5A6D82");
            Btn(key).Background=chosen?Brushes.White:Brushes.Transparent;
        }
    }
    static string Value(Map data, string key) {
        if(data==null || !data.ContainsKey(key) || data[key]==null)return "";
        return data[key].ToString();
    }
    static string OrDash(string s){return String.IsNullOrWhiteSpace(s)?"—":s;}

    void SelectCar(int number) {
        if(current==null)return;
        int n=current.Cars.Count;
        carIndex=Math.Max(0,Math.Min(number,n-1));
        Btn("PrevCar").IsEnabled=carIndex>0;
        Btn("NextCar").IsEnabled=carIndex<n-1;
        Show("PrevCar",n>1);Show("NextCar",n>1);
        Set("Car",n==0?"Результат":("Машина "+(carIndex+1)+" из "+n));
        Get<ScrollViewer>("Details").ScrollToTop();
        var car=n==0?null:current.Cars[carIndex];
        var plate=car==null?null:car["plate"] as Map;
        currentText=Value(plate,"text");
        bool valid=currentText.Length>=8;
        Get<Image>("Crop").Source=n>0?current.Crops[carIndex]:null;
        Set("Missing",n==0?"Автомобили не найдены":"Табличка не найдена");
        Show("Missing",plate==null); Show("PlateLine",valid);
        Btn("Copy").IsEnabled=valid;
        Set("Main",valid?currentText.Substring(0,6):"");
        Set("Region",valid?currentText.Substring(6):"");
        Set("Hint",n==0?"Попробуйте фото, где автомобиль виден целиком.":
            plate==null?"Попробуйте другой ракурс или выберите другую машину.":
            valid?"Сверьте номер и регион с фотографией.":
            Value(plate,"decision")=="small"?"Номер слишком мелкий. Выберите более крупный снимок.":
            "Не удалось подтвердить номер. Проверьте фото или выберите другой кадр.");
        Show("Measurements",n>0);
        if(n==0)return;
        string size="—";
        if(plate!=null) {
            var box=(System.Collections.IList)plate["box"];
            size=((int)box[2]-(int)box[0])+" × "+((int)box[3]-(int)box[1])+" пикс.";
        }
        Set("Size",size);
        Set("RawMain",valid?OrDash(Value(plate,"raw_main")):"—");
        Set("RawRegion",valid?OrDash(Value(plate,"raw_region")):"—");
        Txt("RawMain").ToolTip=Txt("RawMain").Text;
        Txt("RawRegion").ToolTip=Txt("RawRegion").Text;
        Set("Rectified",Value(plate,"rectified")==""?"—":Convert.ToBoolean(plate["rectified"])?"Да":"Нет");
        Set("Votes",OrDash(Value(plate,"matches")));
        bool measured=engine=="easyocr" && Value(plate,"score_ocr")!="";
        Set("OcrScore",measured?Convert.ToDouble(plate["score_ocr"]).ToString("0.000", System.Globalization.CultureInfo.GetCultureInfo("ru-RU")):"—");
    }


    void Zoom() {
        if(current==null || busy)return;
        var picture=new Image{Source=Get<Image>("Photo").Source, Stretch=Stretch.Uniform};
        RenderOptions.SetBitmapScalingMode(picture,BitmapScalingMode.HighQuality);
        var scroll=new ScrollViewer{Content=picture,HorizontalScrollBarVisibility=ScrollBarVisibility.Disabled,
            VerticalScrollBarVisibility=ScrollBarVisibility.Disabled};
        var large=new Window{Owner=win,Title=Path.GetFileName(currentFile)+"   ·   Щелчок — масштаб   ·   Esc — назад",
            WindowStartupLocation=WindowStartupLocation.CenterOwner,Width=win.Width,Height=win.Height,
            WindowState=WindowState.Maximized, Background=ColorOf("#172A3C"), Content=scroll};
        bool full=false;
        picture.Cursor=Cursors.Hand;
        picture.MouseLeftButtonUp+=delegate {
            full=!full;
            var bitmap=(BitmapSource)picture.Source;
            picture.Width=full?Math.Max(bitmap.PixelWidth,large.ActualWidth*1.6):Double.NaN;
            picture.Height=full?picture.Width*bitmap.PixelHeight/bitmap.PixelWidth:Double.NaN;
            scroll.HorizontalScrollBarVisibility=scroll.VerticalScrollBarVisibility=
                full?ScrollBarVisibility.Auto:ScrollBarVisibility.Disabled;
            if(full) {
                scroll.UpdateLayout();
                scroll.ScrollToHorizontalOffset(scroll.ScrollableWidth/2);
                scroll.ScrollToVerticalOffset(scroll.ScrollableHeight/2);
            }
        };
        large.KeyDown+=delegate(object o,KeyEventArgs e){if(e.Key==Key.Escape)large.Close();};
        large.ShowDialog();
    }

    void WriteFile(string path,bool jpg) {
        if(String.Equals(Path.GetFullPath(path),Path.GetFullPath(currentFile),StringComparison.OrdinalIgnoreCase))
            throw new IOException("Выберите другое имя, чтобы сохранить исходную фотографию.");
        if(jpg)File.WriteAllBytes(path,current.Jpeg);
        else File.WriteAllText(path,current.Json,new UTF8Encoding(false));
    }
    void Save(bool jpg) {
        if(current==null || busy)return;
        string ext=jpg?".jpg":".json";
        var dlg=new SaveFileDialog {Title=jpg?"Сохранить кадр с разметкой":"Сохранить результат распознавания",
            FileName=Path.GetFileNameWithoutExtension(currentFile)+"_"+engine+ext, DefaultExt=ext,
            Filter=jpg?"Изображение JPG (*.jpg)|*.jpg":"Данные JSON (*.json)|*.json", OverwritePrompt=true};
        if(dlg.ShowDialog(win)!=true)return;
        try {
            WriteFile(dlg.FileName,jpg);
            Set("Status","Сохранено  ·  "+Path.GetFileName(dlg.FileName));
        } catch(Exception ex){MessageBox.Show(win,ex.Message,"Сохранение",MessageBoxButton.OK,MessageBoxImage.Warning);}
    }

#if CHECK
    static string CheckPath(string name) {
        string folder=Path.Combine(AppDomain.CurrentDomain.BaseDirectory,"src","check");
        Directory.CreateDirectory(folder);
        return Path.Combine(folder,name);
    }

    async Task Snapshot(string name,Window source=null) {
        await Task.Delay(250);
        var root=(FrameworkElement)(source??win).Content;
        root.UpdateLayout();
        var bitmap=new RenderTargetBitmap((int)root.ActualWidth,(int)root.ActualHeight,96,96,PixelFormats.Pbgra32);
        bitmap.Render(root);
        var encoder=new PngBitmapEncoder();encoder.Frames.Add(BitmapFrame.Create(bitmap));
        using(var file=File.Create(CheckPath(name+".png")))encoder.Save(file);
    }
    async Task CheckMetrics(string suffix) {
        var metrics=Metrics.Create(win,home,engine);
        try {
            metrics.Show();
            if(!metrics.Title.Contains(Metrics.EngineLabel(engine)))
                throw new Exception("Metrics title "+metrics.Title);
            await Snapshot("window-metrics"+suffix,metrics);
            var body=(StackPanel)((ScrollViewer)metrics.Content).Content;
            var selector=(ComboBox)body.Children[1];
            if(selector.SelectedIndex!=0 || !selector.SelectedItem.ToString().StartsWith("Основная контрольная серия")
                || !selector.SelectedItem.ToString().EndsWith(" 93")) throw new Exception("Expected newtest, n=93");
            for(int i=0;i<selector.Items.Count;i++)selector.SelectedIndex=i;
        } finally {metrics.Close();}
    }
    void CheckExport(string suffix) {
        string prefix=CheckPath("ui-export"+suffix);
        WriteFile(prefix+".json",false); WriteFile(prefix+".jpg",true);
        string json=File.ReadAllText(prefix+".json");
        var data=new JavaScriptSerializer().Deserialize<Map>(json);
        if(Value(data,"engine")!=engine || !data.ContainsKey("vehicles") || json.Contains("base64,"))
            throw new Exception("JSON export "+engine);
        foreach(Map car in (System.Collections.IEnumerable)data["vehicles"]) {
            var plate=car["plate"] as Map;
            if(car.ContainsKey("score") || (plate!=null && plate.ContainsKey("score")))
                throw new Exception("Detector scores in desktop export");
        }
        using(var stream=File.OpenRead(prefix+".jpg")) {
            var image=new JpegBitmapDecoder(stream,BitmapCreateOptions.None,BitmapCacheOption.OnLoad).Frames[0];
            if(image.PixelWidth!=current.Width || image.PixelHeight!=current.Height)
                throw new Exception("JPG export "+engine);
        }
    }
    void CheckResult(Recognition.Result previous,string file,string expected) {
        if(engine!=expected || current==null || ReferenceEquals(current,previous) || currentFile!=file
            || current.Cars.Count==0 || current.Original==null || current.Marked==null)
            throw new Exception("Response "+expected+" "+file);
        var plate=current.Cars[0]["plate"] as Map;
        if(plate==null || !plate.ContainsKey("raw_main") || !plate.ContainsKey("raw_region")
            || !plate.ContainsKey("rectified") || !plate.ContainsKey("matches") || !plate.ContainsKey("decision")
            || (Get<DockPanel>("ScoreLine").Visibility==Visibility.Visible)!=(expected=="easyocr")
            || Txt("RawMain").Text!=(currentText.Length>=8?OrDash(Value(plate,"raw_main")):"—")
            || Txt("RawRegion").Text!=(currentText.Length>=8?OrDash(Value(plate,"raw_region")):"—")
            || Txt("Votes").Text!=OrDash(Value(plate,"matches"))
            || currentText!=Value(plate,"text"))
            throw new Exception("OCR fields "+expected+" "+file);
        if(expected=="easyocr") {
            if(!plate.ContainsKey("score_ocr")) throw new Exception("Missing score_ocr");
            if(plate["score_ocr"]!=null) {
                double score=Convert.ToDouble(plate["score_ocr"]);
                if(!(score>=0 && score<=1) || Txt("OcrScore").Text=="—") throw new Exception("Invalid score_ocr");
            }
        }
    }
    async Task Smoke() {
        if(examples.Count!=16)throw new Exception("Gallery "+examples.Count);
        await Load(examples[0]);
        CheckResult(null,examples[0],"easyocr");
        await Snapshot("window");
        CheckExport("");
        await CheckMetrics("");
        Toggle(false); if(!ReferenceEquals(Get<Image>("Photo").Source,current.Original))throw new Exception("Toggle");
        var previous=current;
        await SwitchEngine("baseline");
        CheckResult(previous,examples[0],"baseline");
        await Snapshot("window-baseline");
        CheckExport("-baseline");
        await CheckMetrics("-baseline");
        previous=current;
        await Load(examples[1]);
        CheckResult(previous,examples[1],"baseline");
        await Snapshot("window-toyota-baseline");
        previous=current;
        await SwitchEngine("easyocr");
        CheckResult(previous,examples[1],"easyocr");
        await Snapshot("window-toyota");
        previous=current;
        await Load(examples[2]);
        CheckResult(previous,examples[2],"easyocr");
        await Snapshot("window-pickup");
        await Load(examples[3]);
        if(currentFile!=examples[3] || current.Cars.Count<2)throw new Exception("Multiple vehicles");
        SelectCar(1);
        if(carIndex!=1)throw new Exception("Car change");
        await Snapshot("window-other");
        previous=current;
        string white=examples.Single(f=>Path.GetFileName(f)=="white.jpg");
        await Load(white);
        CheckResult(previous,white,"easyocr");
        if (current.Cars.Count!=2 || (current.Cars[0]["plate"] as Map)["text"].ToString()!="А451СО797")
            throw new Exception("Unexpected white car recognition");
        await Snapshot("window-white");
        CheckExport("-white");
        previous=current;
        string dirty=Path.Combine(home,"demo","11987.jpg");
        await Load(dirty);
        CheckResult(previous,dirty,"easyocr");
        if (currentText!="" || Btn("Copy").IsEnabled || Txt("RawMain").Text!="—" ||
            Txt("RawRegion").Text!="—" || Value(current.Cars[0]["plate"] as Map,"decision")!="reject")
            throw new Exception("Unconfirmed reading in UI");
        await Snapshot("window-dirty");
        CheckExport("-dirty");
        win.Width=900;win.Height=610;
        previous=current;
        await Load(examples[5]);
        CheckResult(previous,examples[5],"easyocr");
        await Snapshot("window-small");
        previous=current;
        await SwitchEngine("baseline");
        CheckResult(previous,examples[5],"baseline");
        await Snapshot("window-small-baseline");
        File.WriteAllText(CheckPath("ui-pass.txt"),"OK easyocr / baseline "+examples.Count);
    }
#endif
}
