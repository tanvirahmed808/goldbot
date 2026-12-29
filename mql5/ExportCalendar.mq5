//+------------------------------------------------------------------+
//|                                               ExportCalendar.mq5 |
//| Exports the MT5 economic calendar for USD events to a CSV file.  |
//|                                                                  |
//| READ-ONLY: this script only reads the built-in economic calendar |
//| and writes one file. It contains no trading functions at all:    |
//| it cannot place, modify or close a trade.                        |
//|                                                                  |
//| Output: <terminal data folder>\MQL5\Files\calendar_usd.csv       |
//| All times are TRADE SERVER time (the calendar functions use it). |
//+------------------------------------------------------------------+
#property script_show_inputs false
#property description "Exports USD economic calendar events to MQL5\\Files\\calendar_usd.csv. Read-only."

#define OUTPUT_FILE "calendar_usd.csv"
#define FIRST_YEAR  2018

//--- turn the importance code into a short word
string ImportanceText(const ENUM_CALENDAR_EVENT_IMPORTANCE importance)
  {
   switch(importance)
     {
      case CALENDAR_IMPORTANCE_LOW:      return "LOW";
      case CALENDAR_IMPORTANCE_MODERATE: return "MODERATE";
      case CALENDAR_IMPORTANCE_HIGH:     return "HIGH";
     }
   return "NONE";
  }

//--- put text in quotes so that commas inside an event name do not break the CSV
string Quoted(string text)
  {
   StringReplace(text, "\"", "\"\"");
   return "\"" + text + "\"";
  }

//--- a number as text, or an empty field when the value is missing
string NumberOrEmpty(const bool has_value, const double value)
  {
   if(!has_value)
      return "";
   return DoubleToString(value, 6);
  }

//+------------------------------------------------------------------+
//| Script start                                                     |
//+------------------------------------------------------------------+
void OnStart()
  {
   int file = FileOpen(OUTPUT_FILE, FILE_WRITE | FILE_TXT | FILE_ANSI, 0, CP_UTF8);
   if(file == INVALID_HANDLE)
     {
      Alert("ExportCalendar: cannot open ", OUTPUT_FILE, ", error ", GetLastError());
      return;
     }
   FileWriteString(file, "time,event_id,event_name,importance,actual,forecast,previous,revised_previous\r\n");

   MqlDateTime now;
   TimeToStruct(TimeTradeServer(), now);

   int total = 0;
   int failed_years = 0;

   //--- one request per year keeps each request small
   for(int year = FIRST_YEAR; year <= now.year; year++)
     {
      datetime from = StringToTime(StringFormat("%d.01.01 00:00", year));
      datetime to   = StringToTime(StringFormat("%d.01.01 00:00", year + 1)) - 1;
      if(to > TimeTradeServer())
         to = TimeTradeServer();

      MqlCalendarValue values[];
      ResetLastError();
      CalendarValueHistory(values, from, to, NULL, "USD");
      int count = ArraySize(values);
      int error = GetLastError();
      if(count == 0 && error != 0)
        {
         Print("ExportCalendar: year ", year, " failed, error ", error);
         failed_years++;
         continue;
        }

      for(int i = 0; i < count; i++)
        {
         //--- the event description holds the name and the importance
         MqlCalendarEvent event;
         string name = "";
         string importance = "NONE";
         if(CalendarEventById(values[i].event_id, event))
           {
            name = event.name;
            importance = ImportanceText(event.importance);
           }

         string line = TimeToString(values[i].time, TIME_DATE | TIME_SECONDS) + "," +
                       IntegerToString(values[i].event_id) + "," +
                       Quoted(name) + "," +
                       importance + "," +
                       NumberOrEmpty(values[i].HasActualValue(),   values[i].GetActualValue())   + "," +
                       NumberOrEmpty(values[i].HasForecastValue(), values[i].GetForecastValue()) + "," +
                       NumberOrEmpty(values[i].HasPreviousValue(), values[i].GetPreviousValue()) + "," +
                       NumberOrEmpty(values[i].HasRevisedValue(),  values[i].GetRevisedValue())  + "\r\n";
         FileWriteString(file, line);
        }

      Print("ExportCalendar: year ", year, ": ", count, " rows");
      total += count;
     }

   FileClose(file);

   string message = StringFormat("ExportCalendar finished: %d rows written to MQL5\\Files\\%s", total, OUTPUT_FILE);
   if(failed_years > 0)
      message += StringFormat(" (%d year(s) FAILED, see the Experts tab)", failed_years);
   Print(message);
   Alert(message);
  }
//+------------------------------------------------------------------+
