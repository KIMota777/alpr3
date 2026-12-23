using System;
using System.IO;
using System.Windows;
using System.Windows.Media;
using System.Windows.Media.Imaging;

internal static class MakeIcon {
    [STAThread]
    static void Main() {
        var shape = new DrawingVisual();
        using (var ctx = shape.RenderOpen()) {
            var blue = new SolidColorBrush(Color.FromRgb(21,90,212));
            ctx.DrawRoundedRectangle(blue,null,new Rect(2,2,124,124),30,30);
            var pen = new Pen(Brushes.White,6);
            pen.LineJoin = PenLineJoin.Round;
            pen.StartLineCap = pen.EndLineCap = PenLineCap.Round;
            ctx.DrawGeometry(null,pen,Geometry.Parse("M22,51 L22,34 43,34 M85,34 L106,34 106,51 M106,77 L106,94 85,94 M43,94 L22,94 22,77"));
            ctx.DrawRoundedRectangle(Brushes.White,null,new Rect(35,52,58,24),4,4);
            ctx.DrawRectangle(blue,null,new Rect(76,52,4,24));
        }
        var bmp=new RenderTargetBitmap(128,128,96,96,PixelFormats.Pbgra32);
        bmp.Render(shape);
        var encoder=new PngBitmapEncoder();
        encoder.Frames.Add(BitmapFrame.Create(bmp));
        var s=new MemoryStream();encoder.Save(s);
        using (var file=new BinaryWriter(File.Create("app.ico"))) {
            file.Write(new byte[]{0,0,1,0,1,0,128,128,0,0,1,0,32,0});
            file.Write((int)s.Length);file.Write(22);file.Write(s.ToArray());
        }
    }
}
