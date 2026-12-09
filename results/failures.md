# Failure Analysis Candidates

- **Source labels:** `data\to_label_ready.csv` (**60** reviews, `max_rows=None`)
- **Sentiment model:** `cardiffnlp/twitter-roberta-base-sentiment-latest` — **15** sentiment misclassifications
- **Theme method:** `sentence_level` (std `>= 0.45`, delivery hybrid `>= 0.15`) — **54** reviews with at least one theme error

---

## 1. Misclassified Sentiment Cases (Highest-Confidence Errors First)

### S1. `R032` — True: `negative` | Predicted: `positive` (confidence: `0.927`, neg=`0.020`, pos=`0.927`)
> i was super excited to try quiet storm when i moved to pittsburgh because all of the reviews i read were fantastic. however, i have visited multiple times now continuously hoping for improvement and each time i've been disappointed. let's start with the good things. QS has a great atmosphere, it definitely helped the transition from austin. very chill "hippie" vibe. however, the servers although friendly can sometimes be a touch "hippie-elitest". the food was alright. their homefries were quite tasty but little else has tantalized my taste buds and i have tried many things. i do love their thai dressing, very yummy on the salads. will i continue to go back? probably, wishful thinking is a good thing.

### S2. `R016` — True: `neutral` | Predicted: `positive` (confidence: `0.888`, neg=`0.028`, pos=`0.888`)
> Chuck e Cheese is going to be Chuck E Cheese. Lots of germs spreading without a doubt but this is the only Chuck e Cheese I would take my kids to in town. It's overprice of course, but it makes the kids happy! We actually love their buffalo wings here and their pizza is ok. The sweet tea is nasty here so don't get it!

### S3. `R024` — True: `negative` | Predicted: `positive` (confidence: `0.887`, neg=`0.010`, pos=`0.887`)
> I like the design of this place. It has a huge outdoor patio area, plus balcony, plus indoor seating. We were seated pretty quickly and our server was fairly prompt with our drinks and order even though it was busy. I ordered the Vanna White veggie wrap which is described as grilled veggies and feta cheese in a wrap. Unfortunately there were no grilled veggies in it! It was filled about 85% with lettuce and raw, red onion. The rest was cold black beans, corn, and zucchini and a very light sprinkle of feta. The fries and coleslaw were good. Ketchup and mustard bottles on the table were on their last leg and basically empty. Bathrooms were very dirty with broken soap dispensers, broken door locks and sanitary bins hanging sideways by one last bolt. I want to like this place more, but it felt like no one cared anymore about general upkeep and food quality. Too bad.

### S4. `R051` — True: `neutral` | Predicted: `positive` (confidence: `0.838`, neg=`0.012`, pos=`0.838`)
> Occasionally I just feel like going out for just basic breakfast, i come to this particular MacDonald's. It's a place to have a big breakfast and watch some of the interesting people that you now are regulars among others. It's always clean and the service pretty quick. it's by no means and exciting venue! is okay for what it is. I am not a big breakfast eater so it serves the purpose when I am in that particular mood. When I am traveling I often go to a MacDonald's for breakfast. I usually need to eat something and can count on pretty standard fare and a decent price. If it's just before catching a plane in the morning, a Greek meal that I might prefer first thing in the morning might not set well at takeoff as a big breakfast..

### S5. `R001` — True: `negative` | Predicted: `positive` (confidence: `0.832`, neg=`0.043`, pos=`0.832`)
> Can't remember the last time I was at a Hard Rock Cafe. This visit was only memorable for 1) Amanda Peachey's gorgeous face and voice 2) the jungle like humidity inside the place. Our servers were attentive. Our drinks were frequently refilled. But it's just not as "hard rock" when it's so family friendly. It's a very small space, and being in downtown Phoenix on a Saturday night in summer, it was sparsely populated as well. Maybe I'm missing the point, but overpriced drinks and signed guitars on the walls do not bang my shutters.

### S6. `R030` — True: `positive` | Predicted: `negative` (confidence: `0.734`, neg=`0.734`, pos=`0.059`)
> im not sure if this update is kosher but fuck it. i update for three reasons. 1. brother just got back from visiting the mom in phoenix. he went there with said mother based on my rec and loved it. his vivid descriptions of his pastrami, corned beef and chopped liver sandwich have been torturing me nightly since his return. 2. no jewish deli in portland can touch this deli. memories of scotts + sad reality of portland deli scene= 5+ star upgrade. 3. i'm quite sure the only reason i gave it four instead of five stars initially was because of the lame name. that was rude of me. yeah, so, it does have a lame ass name. maybe only 4 jewish mothers in the 80s named their kids scott- it's a pretty goyshe name and i dont get it. but judging on the name was shallow and superficial of me. already looking into best practices regarding chopped liver delivery methods.

### S7. `R037` — True: `negative` | Predicted: `neutral` (confidence: `0.662`, neg=`0.265`, pos=`0.073`)
> Here is our experience on my friend's daughter's birthday party:- I and my wife attended my friend's daughter's birthday party here recently. My friend mentioned that they finalized the menu for the lunch buffet a week in advance. The restaurant chef at the last moment on the day of party, just one hour before lunch, told that they did not get the "PANEER/cheese". They can substitute it for "MALAI KOFTA". It was unbelievable that they changed the dish at the last moment requested by my friends as 50% guests were vegetarian and hence need a cheese / "PANEER" entree. On the other hand the "MALAI KOFTA" was just "POTATO" in the gravy. The quality of food in this party was awfully bad. This is a humble request to all INDIAN Americans and all NON-INDIAN Americans that please don't throw your money by going to this restaurant. We are not here to misguide you or someone from a competitor restaurant. You can confirm these details with me anytime, I am engineer by profession. I was thinking to host my son's birthday party over here next month but I am lucky to get an experience before hand. I will NEVER NEVER recommend this place EVER.

### S8. `R025` — True: `positive` | Predicted: `negative` (confidence: `0.604`, neg=`0.604`, pos=`0.022`)
> Only complaint was when we arrived we were basically told we had to wait for another party to arrive prior to being seated. Was told we could go to bar---after saying no we wanted to be seated they agreed. We made reservations for 3 and had no idea who other party was so why could we not be seated---we were not asking to be served. Over all experience was nice. Waitress very nice and attentive and so was Chef.

### S9. `R053` — True: `neutral` | Predicted: `positive` (confidence: `0.561`, neg=`0.163`, pos=`0.561`)
> I have mixed feelings about Ritters. I love it's location and of course the fact it's open 24/7 but you don't quite get what you pay for, compared to other diners. I do however love their pie! I got the strawberry shortcake and it was very large and delicious, definitely recommend.

### S10. `R034` — True: `neutral` | Predicted: `negative` (confidence: `0.559`, neg=`0.559`, pos=`0.066`)
> I went here last night slummin'. Uh huh, that's right, I said it. This is not the go to place for authentic Mexican food, by now most people know this. It's what many would call "Americanized." I had the enchiladas suiza. One with cheese, one with spinach. The flavors appealed to the "fat American who likes cheese" in me. The freezer burned spinach with crunchy leaf stems was not so pleasing however. I wasn't overly offended by anything, because I went in here knowing it would be mediocre Americanized Mexican food complete with kitschy decor. Bonuses of the night included well, not much, but hey, the waitress was hot.

### S11. `R023` — True: `negative` | Predicted: `neutral` (confidence: `0.551`, neg=`0.377`, pos=`0.072`)
> Would love to comment on the food, but did not get any. Had a meeting in adjacent building and along with about 10 others chose Zoom for lunch. There were a couple other customers there, but nothing resembling a rush. Ordering and paying where as expected, but then the wait began. After a considerable wait I inquired about when my salad and a couple of the other folks' sandwiches may be ready, was assured it would be right out. A while later the sandwiches were, salad was still being made, but was reassured it would be right out. After waiting half an hour I requested a refund. They wanted me to wait "just a minute" yet it was obvious they had not started the salad while the meeting was starting. They did refund my money. They were not busy. In our time there perhaps there were 20 patrons, including us. Upon returning to the meeting the residents informed us it was not where they would have gone, obviously explaining the absence of customers. There are good restaurants and fast food within walking distance. The soda (self serve) was nothing to write about. The employees were pleasant - yet ultimately ineffective. If you have nothing to do and all day to do it this could be your place. Just don't go there to eat.

### S12. `R043` — True: `neutral` | Predicted: `negative` (confidence: `0.545`, neg=`0.545`, pos=`0.161`)
> Service was good except they forgot to give us the basket of biscuits which we received promptly after we asked for it. The fried oysters were a disappointment. the breading fell off and they seemed under cooked. The lamb was cooked and seasoned perfectly. The dumplings that came with it were mediocre as was the cheesy creamed spinach. The short rib was tasty served on a bed of potato hash also good. The peach cobbler was not made with fresh peaches and should be skipped.

### S13. `R026` — True: `neutral` | Predicted: `positive` (confidence: `0.508`, neg=`0.193`, pos=`0.508`)
> The sushi is great but the food on the bar is very average to below in my opinion. We very rarely come but sometimes brave the little food choice for some sushi. Tips:ask Tony at the sushi bar for a crazy roll! If you like egg drop soup you will want to skip it here, it's bland.

### S14. `R036` — True: `neutral` | Predicted: `negative` (confidence: `0.411`, neg=`0.411`, pos=`0.224`)
> The word "saloon " is pretty misleading as they only had 2 beers on tap. I can't say we experienced any meanness from the staff like previous reviewers- everyone was very nice. It was the rest of the clientele that were sketchy and terrifying. It's not a nice/fancy restaurant but it us within walking distance of the many hotels- be sure to bring your pepper spray or concealed carry! Expansive menu from Italian to Greek, even Mexican! I had the chicken fajitas and I was surprised how much I enjoyed them! Portion large enough for 2 meals. My hubby had a burger and he thought it was fine. For 2 of us to eat and have a few beers it was a ridiculously cheap $34 While I can't say we will go back we did not have a bad experience.

### S15. `R012` — True: `negative` | Predicted: `neutral` (confidence: `0.368`, neg=`0.342`, pos=`0.290`)
> Stopped by here once on my way home from a movie at the Arizona Center. I had the SW Turkey, or whatever they call it with the guacamole on it. I thought the sandwich was delicious, though pretty expensive at $7. I know you guys have high rent in that complex, but c'mon! The service was pretty poor even though it was empty inside. I tried making small talk conversation with the guy behind the counter asking how long they had been there, etc. He didn't seem to want any part of talking to his customers. +1 for the food -5 for ass hole employees.

---

## 2. Misclassified Theme Cases (False Positives & False Negatives)

### T1. `R037` — True: `food quality, order accuracy, price, staff` | Predicted: `(none)`
> Here is our experience on my friend's daughter's birthday party:- I and my wife attended my friend's daughter's birthday party here recently. My friend mentioned that they finalized the menu for the lunch buffet a week in advance. The restaurant chef at the last moment on the day of party, just one hour before lunch, told that they did not get the "PANEER/cheese". They can substitute it for "MALAI KOFTA". It was unbelievable that they changed the dish at the last moment requested by my friends as 50% guests were vegetarian and hence need a cheese / "PANEER" entree. On the other hand the "MALAI KOFTA" was just "POTATO" in the gravy. The quality of food in this party was awfully bad. This is a humble request to all INDIAN Americans and all NON-INDIAN Americans that please don't throw your money by going to this restaurant. We are not here to misguide you or someone from a competitor restaurant. You can confirm these details with me anytime, I am engineer by profession. I was thinking to host my son's birthday party over here next month but I am lucky to get an experience before hand. I will NEVER NEVER recommend this place EVER.

- **False Negatives (labeled but missed):** `food quality` (max_sim=0.417); `order accuracy` (max_sim=0.273); `price` (max_sim=0.365); `staff` (max_sim=0.428)

### T2. `R003` — True: `food quality, price, staff` | Predicted: `delivery, staff`
> Green Garden is not, by any means, the pinnacle of Chinese food. It is, however, a suitable meal for reasonable prices. The staff is very friendly and casual. After so many years of eating there, they know my family and it is nice to remembered after having spent so much money there. Our regular dishes of fried dumplings, chicken and broccoli, etc. are all well done standards of Chinese takeout. It may not be spectacular but it gets the job done. When push comes to shove, Green Garden is an acceptable restaurant with great service. I will always be a regular (save something horrendous happens with one of our meals, but is hasn't happened yet).

- **False Positives (predicted but not labeled):** `delivery` (sim=0.155; trigger: *"are all well done standards of Chinese takeout."*)
- **False Negatives (labeled but missed):** `food quality` (max_sim=0.360); `price` (max_sim=0.384)

### T3. `R008` — True: `food quality, price, wait time` | Predicted: `(none)`
> Surprised by an awful experience...was told by co-workers that this place had awesome food...unfortunately this is far from the truth. I ordered the half salad/soup combo , thinking how can you screw that up...well Toms managed to do just that after waiting over 45 minutes during lunch for our food to come it was the most pathetic meal I've ever seen . I can't believe I paid over $12 for an iceberg lettuce mix not what is expected at that price add four measly strips of chicken and super oily dressing and you have what may be the worst salad ever. Oh let's not forget the tiny cup of soup which was mainly broth and I feel like I was totally ripped off.

- **False Negatives (labeled but missed):** `food quality` (max_sim=0.382); `price` (max_sim=0.330); `wait time` (max_sim=0.300)

### T4. `R012` — True: `food quality, price, staff` | Predicted: `(none)`
> Stopped by here once on my way home from a movie at the Arizona Center. I had the SW Turkey, or whatever they call it with the guacamole on it. I thought the sandwich was delicious, though pretty expensive at $7. I know you guys have high rent in that complex, but c'mon! The service was pretty poor even though it was empty inside. I tried making small talk conversation with the guy behind the counter asking how long they had been there, etc. He didn't seem to want any part of talking to his customers. +1 for the food -5 for ass hole employees.

- **False Negatives (labeled but missed):** `food quality` (max_sim=0.348); `price` (max_sim=0.413); `staff` (max_sim=0.322)

### T5. `R013` — True: `food quality, price, staff, wait time` | Predicted: `staff`
> Hi, Every Year since I moved here to Pittsburgh since 2003 we went to the Getaway for St Patrick's Day. 3 years ago the food was terrible, but upon taking the extra order back to the restaurant the next day the owner was very nice & refunded some of my money & promised next year would be great!, It was as he said Great, but this Year was so disappointing my family & I will never go back! The staff was very nice, but we waited 20 mins for a table as we were seated at 6pm the waitress asks us for our order & 2 out of 3 of us had our heart set on the traditional Corn beef n Cabbage dinner, her reply was we are out of that for a while now! That info should have been given to us before we waited to be seated so we could have gone elsewhere, and My dinner was "Irish Lamb Stew" I counted the lamb pieces in that stew I got 4 tiny little chunks so I paid for mashed potatoes & lamb gravy it was terrible and expensive. Avoid Them on St. Pat's Day Band was Terrible as well!

- **False Negatives (labeled but missed):** `food quality` (max_sim=0.438); `price` (max_sim=0.352); `wait time` (max_sim=0.381)

### T6. `R016` — True: `cleanliness, food quality, price` | Predicted: `(none)`
> Chuck e Cheese is going to be Chuck E Cheese. Lots of germs spreading without a doubt but this is the only Chuck e Cheese I would take my kids to in town. It's overprice of course, but it makes the kids happy! We actually love their buffalo wings here and their pizza is ok. The sweet tea is nasty here so don't get it!

- **False Negatives (labeled but missed):** `cleanliness` (max_sim=0.392); `food quality` (max_sim=0.385); `price` (max_sim=0.294)

### T7. `R020` — True: `food quality, price, staff` | Predicted: `(none)`
> I wish I had read the previous review first. My boyfriend and I were craving a Cajun Chicken biscuit for breakfast so he picked it up and brought it home. The chicken was so dry, hard and overcooked it was like chicken jerky & didn't even taste anything like it should. We were so disappointed so he called to tell the manager and she didn't offer us a better one or anything free next time. It was just a waste of $10 because we couldn't eat it. They probably won't get my business again!

- **False Negatives (labeled but missed):** `food quality` (max_sim=0.318); `price` (max_sim=0.314); `staff` (max_sim=0.194)

### T8. `R029` — True: `food quality, price, wait time` | Predicted: `(none)`
> Yum. I love when places surprise you! Brunch is my passion so I am always on the hunt for new spots. I love the Pamela's scene but sometimes you need that bloody mary to hold you off until you can dig into your home fries. BLOODY MARY BAR, O HEY! Pros: breakfast and booze, huge portions ( I got a side of oatmeal and it was double a meal portion), CHEAP!!!!, Early hours Cons: Parking is a bitch, slower (a huge party sat before us though) Def will be back for some day drinking

- **False Negatives (labeled but missed):** `food quality` (max_sim=0.255); `price` (max_sim=0.366); `wait time` (max_sim=0.262)

### T9. `R040` — True: `food quality, staff` | Predicted: `delivery`
> worst. steak. ever. Why oh why can't we rate zero stars?! Or better still, negative stars! Update: Had to go again because my aunt is insane. Knowing how bad the steak is, I ordered the shrimp. 10 times worse than the steak. The salad bar that people rave about? Laughably bad. Seriously, have you never been outside of Champaign and seen a real salad bar? Hell, even the Courier Cafe in Urbana has a better salad bar! Our waitress--and I wish I could remember her name-- was excellent, but she couldn't save the meal. DISGUSTING.

- **False Positives (predicted but not labeled):** `delivery` (sim=0.292; trigger: *"Hell, even the Courier Cafe in Urbana has a better salad bar!"*)
- **False Negatives (labeled but missed):** `food quality` (max_sim=0.430); `staff` (max_sim=0.406)

### T10. `R043` — True: `food quality, order accuracy, staff` | Predicted: `(none)`
> Service was good except they forgot to give us the basket of biscuits which we received promptly after we asked for it. The fried oysters were a disappointment. the breading fell off and they seemed under cooked. The lamb was cooked and seasoned perfectly. The dumplings that came with it were mediocre as was the cheesy creamed spinach. The short rib was tasty served on a bed of potato hash also good. The peach cobbler was not made with fresh peaches and should be skipped.

- **False Negatives (labeled but missed):** `food quality` (max_sim=0.297); `order accuracy` (max_sim=0.301); `staff` (max_sim=0.424)

### T11. `R052` — True: `cleanliness, food quality, staff` | Predicted: `(none)`
> Forget it. They get a negative star! I love a good DQ cone or blizzard just as much as the next person, but a complete failure was at hand on my first visit to this particular DQ. Let's just say....I watched a cook with a large beard and very long hair (both uncovered) toss a uncooked frozen chicken breast someone ordered directly on a dirty counter before putting it into their cooking machine (some sort of microwave)...ah ya. Do Not eat food here, unless you like the thrill of being poisoned. As for the ice cream---I have never been to a DQ where I've been told they were out of a specific blizzard mix. I completely understand that having multiple 16 year old kids run the store might sound great in theory for cheap easy labor, but they are ruining the franchise and spending the owner's money as I watched them give away multiple items free to a group on their friends sitting at a table in the back. This DQ does not even deserve 1 star. I read a review that said call the Health dept.....Seriously, someone call them!

- **False Negatives (labeled but missed):** `cleanliness` (max_sim=0.352); `food quality` (max_sim=0.332); `staff` (max_sim=0.280)

### T12. `R056` — True: `cleanliness, delivery, food quality, price, staff, wait time` | Predicted: `delivery, food quality, wait time`
> The pizza is good overall--not too much sauce, fantastic crust, okay cheese--and it is great for the price. A little greasy, but once that's wiped away and a little parm is sprinkled on top, the pizza veers towards excellence. $12 and change for the large pie. They also sell 40's and 6-packs of beer, ranging from PBR to Victory and Bell's for somewhat decent prices, around $9 per 6-pack. You can also pick up some Boone's Farm, which I only mention for the sheer hilarity. While I'm happy to take-out from here, I'd probably end up dropping a star if I ever stayed inside for longer than 5 minutes--it's fairly filthy. However, the staff is nice and it never takes longer than 20 minutes for a take-out order to be ready.

- **False Negatives (labeled but missed):** `cleanliness` (max_sim=0.287); `price` (max_sim=0.394); `staff` (max_sim=0.405)

### T13. `R057` — True: `cleanliness, food quality, order accuracy, price, staff` | Predicted: `food quality, price`
> 3/6/12 visit - i am from san francisco bay area and if u want a dive go to china town in san francisco. - this place was dirty like chinatown dive but some of the best food i have every tasted came from a dive. the food was really good and my group ordered a bunch of different things it was all good- a- taste.- prices are reasonable a-. --------they dont speak english very good and got my order wrong. sweet potatoe fries a+ pizza - a eggplant hoagie b+ greek salad b+ gyro a+ if they scrubbed the place down and the lady spoke better english 4 star ****

- **False Negatives (labeled but missed):** `cleanliness` (max_sim=0.384); `order accuracy` (max_sim=0.312); `staff` (max_sim=0.324)

### T14. `R001` — True: `price, staff` | Predicted: `(none)`
> Can't remember the last time I was at a Hard Rock Cafe. This visit was only memorable for 1) Amanda Peachey's gorgeous face and voice 2) the jungle like humidity inside the place. Our servers were attentive. Our drinks were frequently refilled. But it's just not as "hard rock" when it's so family friendly. It's a very small space, and being in downtown Phoenix on a Saturday night in summer, it was sparsely populated as well. Maybe I'm missing the point, but overpriced drinks and signed guitars on the walls do not bang my shutters.

- **False Negatives (labeled but missed):** `price` (max_sim=0.168); `staff` (max_sim=0.338)

### T15. `R004` — True: `food quality, staff, wait time` | Predicted: `staff`
> Pleasantly Surprised!!! After reading so many bad reviews about service, I was ready for some pretty crappy service. I was pleasantly surprised how the staff was friendly, attentive and quick with service. Since so many raved about the potato salad we decided to at least sample a side of it even though we were just there for dessert. It was really good and we wished for a huge bowl of it after. We had the Turtle Sundae, Rootbeer Shake and a Coffee/Caramel Shake. All three desserts were tasty and we can't wait to come back and try other variations.

- **False Negatives (labeled but missed):** `food quality` (max_sim=0.331); `wait time` (max_sim=0.360)

### T16. `R007` — True: `price, staff` | Predicted: `(none)`
> Stopped for an early dinner with my wife,she wanted to try the two for twenty special. As soon as we told the server what we wanted the service went downhill. We did not order any alcohol and we were having the special so this was not going to be a big check for the server but restaruant was not busy so any check should be better than no check. Used the kiosk to pay for meal since i couldn't get the server to come back to check on us.Discount did not show up on kiosk I shouls have been more aware since i had heard a similar comment from another table when we came in. Server said not to worry that the amount was correct. I pushed for reciept showing what was actually being charged to ny card. server said she needed my card and would have to talk to the manager. Finally got my paper reciept with correct charges but kiosk on table showed the over charge and had not adjusted. My wife thought we were going to be billed twice for the same meal, so she has been watching the debit card account. This incident killed my night and the weekend with my wife constantly checking the bank account. This incident is all that my has been talking about to her friends all weekend long, I am sure that this will continue once she gets to work tomorrow.

- **False Negatives (labeled but missed):** `price` (max_sim=0.341); `staff` (max_sim=0.291)

### T17. `R011` — True: `food quality, staff` | Predicted: `(none)`
> Pasta is my second language. Eating pasta is my sport! With that said, I'm always hesitant to get gnocchi because it never seems to be cooked right. It's always gummy and gross. But the waitress assured me the gnocchi here was homemade and very delicious. I took her advice and was served an incredible plate of melt in your mouth light and puffy clouds of Italian magic! Need I say more? Ok I will.... The sauce also tasted delicious and definitely homemade. I was torn between getting the gnocchi or pasta vodka. I would have been totally satisfied with that choice as well. Thankfully, my friend ordered the pasta vodka and I ws able to steal away a couple bites of it. The sauce was fantastic! It was so creamy and had a hint of Parmesan cheese flavor. Cheese makes EVERYTHING better in my eyes (and mouth)! Our server was really fantastic and did a great job with input on our meals and also filling us in on some upcoming events. They're having cooking classes and wine pairing nights, which I'm totally into! Such a great way to get people in the door and eating, plus drinking! Very quaint and cute inside. I went there Thursday and had to hold myself back from not going there again on Saturday. My pasta loving self will sure to be back soon though!

- **False Negatives (labeled but missed):** `food quality` (max_sim=0.360); `staff` (max_sim=0.382)

### T18. `R019` — True: `food quality, price, staff` | Predicted: `food quality`
> I've had fish sandwiches all over Pittsburgh, it's a staple of the burgh diet and one of the dishes we do best. Sadly Wiener World does it worst. A bad fish sandwich in Pittsburgh is like bad BBQ in Texas or a bad cheesesteak in Philadelphia, an offensive abomination that denigrates the pride and reputation of the region. I have never had a worse fish sandwich anywhere (including in fast food hole in the walls) and at $10, this assault on your taste buds doesn't come cheap. It was bad in every way it could be bad. Frozen, greasy, tasteless, heavy on bland batter and light on fish. To add to it, even though the inside of the establishment is large, there are no chairs to sit down (just counters), they don't take cards (cash only, but they do have an atm) and the inside was freezing, I was shivering in the 60* temperature even though it was 80 outside in July. So why do they get 2 stars instead of just 1? My server was very nice, the fries with the sandwich were prepared fresh and were good, and I've heard from many reputable sources that their ice cream is fantastic. That said, I'll be licking my wounds from disappointment for a while before I lick their ice cream.

- **False Negatives (labeled but missed):** `price` (max_sim=0.364); `staff` (max_sim=0.376)

### T19. `R022` — True: `food quality, price` | Predicted: `(none)`
> Last visit was over a year ago and I said I wouldnt go back. Stopped in Friday as a last resort and was pleasantly surprised. We just had a regular pepperoni pizza and some wings. They must have changed something with their pizza because I don't remember it tasting that good. The wings were excellent and perfectly cooked. Also you can't beat a 25oz Blue Moon for $5.50. we'll be back.

- **False Negatives (labeled but missed):** `food quality` (max_sim=0.411); `price` (max_sim=0.292)

### T20. `R023` — True: `food quality, staff, wait time` | Predicted: `wait time`
> Would love to comment on the food, but did not get any. Had a meeting in adjacent building and along with about 10 others chose Zoom for lunch. There were a couple other customers there, but nothing resembling a rush. Ordering and paying where as expected, but then the wait began. After a considerable wait I inquired about when my salad and a couple of the other folks' sandwiches may be ready, was assured it would be right out. A while later the sandwiches were, salad was still being made, but was reassured it would be right out. After waiting half an hour I requested a refund. They wanted me to wait "just a minute" yet it was obvious they had not started the salad while the meeting was starting. They did refund my money. They were not busy. In our time there perhaps there were 20 patrons, including us. Upon returning to the meeting the residents informed us it was not where they would have gone, obviously explaining the absence of customers. There are good restaurants and fast food within walking distance. The soda (self serve) was nothing to write about. The employees were pleasant - yet ultimately ineffective. If you have nothing to do and all day to do it this could be your place. Just don't go there to eat.

- **False Negatives (labeled but missed):** `food quality` (max_sim=0.366); `staff` (max_sim=0.362)

### T21. `R028` — True: `food quality` | Predicted: `food quality, price, wait time`
> If you like fresh, good, normal food check out the Brunch at Fitzgerald's. The restaurant is a nice break from the "fancy & eccentric" food from other places nearby. Food on brunch buffet is fresh, simple and some of the best I've had on a buffet in the Madison area. I would highly recommended a visit to Fitzgerald's any Sunday morning.

- **False Positives (predicted but not labeled):** `price` (sim=0.463; trigger: *"The restaurant is a nice break from the "fancy & eccentric" food from other places nearby."*); `wait time` (sim=0.479; trigger: *"The restaurant is a nice break from the "fancy & eccentric" food from other places nearby."*)

### T22. `R030` — True: `food quality` | Predicted: `delivery`
> im not sure if this update is kosher but fuck it. i update for three reasons. 1. brother just got back from visiting the mom in phoenix. he went there with said mother based on my rec and loved it. his vivid descriptions of his pastrami, corned beef and chopped liver sandwich have been torturing me nightly since his return. 2. no jewish deli in portland can touch this deli. memories of scotts + sad reality of portland deli scene= 5+ star upgrade. 3. i'm quite sure the only reason i gave it four instead of five stars initially was because of the lame name. that was rude of me. yeah, so, it does have a lame ass name. maybe only 4 jewish mothers in the 80s named their kids scott- it's a pretty goyshe name and i dont get it. but judging on the name was shallow and superficial of me. already looking into best practices regarding chopped liver delivery methods.

- **False Positives (predicted but not labeled):** `delivery` (sim=0.265; trigger: *"already looking into best practices regarding chopped liver delivery methods."*)
- **False Negatives (labeled but missed):** `food quality` (max_sim=0.174)

### T23. `R032` — True: `food quality, staff` | Predicted: `(none)`
> i was super excited to try quiet storm when i moved to pittsburgh because all of the reviews i read were fantastic. however, i have visited multiple times now continuously hoping for improvement and each time i've been disappointed. let's start with the good things. QS has a great atmosphere, it definitely helped the transition from austin. very chill "hippie" vibe. however, the servers although friendly can sometimes be a touch "hippie-elitest". the food was alright. their homefries were quite tasty but little else has tantalized my taste buds and i have tried many things. i do love their thai dressing, very yummy on the salads. will i continue to go back? probably, wishful thinking is a good thing.

- **False Negatives (labeled but missed):** `food quality` (max_sim=0.387); `staff` (max_sim=0.400)

### T24. `R033` — True: `food quality, staff` | Predicted: `(none)`
> I must of been eating at another Max's in a pararell universe! Food was terriable, service was worse! Went and got Sushi!

- **False Negatives (labeled but missed):** `food quality` (max_sim=0.320); `staff` (max_sim=0.386)

### T25. `R034` — True: `food quality, staff` | Predicted: `(none)`
> I went here last night slummin'. Uh huh, that's right, I said it. This is not the go to place for authentic Mexican food, by now most people know this. It's what many would call "Americanized." I had the enchiladas suiza. One with cheese, one with spinach. The flavors appealed to the "fat American who likes cheese" in me. The freezer burned spinach with crunchy leaf stems was not so pleasing however. I wasn't overly offended by anything, because I went in here knowing it would be mediocre Americanized Mexican food complete with kitschy decor. Bonuses of the night included well, not much, but hey, the waitress was hot.

- **False Negatives (labeled but missed):** `food quality` (max_sim=0.421); `staff` (max_sim=0.425)

### T26. `R036` — True: `food quality, price, staff` | Predicted: `food quality`
> The word "saloon " is pretty misleading as they only had 2 beers on tap. I can't say we experienced any meanness from the staff like previous reviewers- everyone was very nice. It was the rest of the clientele that were sketchy and terrifying. It's not a nice/fancy restaurant but it us within walking distance of the many hotels- be sure to bring your pepper spray or concealed carry! Expansive menu from Italian to Greek, even Mexican! I had the chicken fajitas and I was surprised how much I enjoyed them! Portion large enough for 2 meals. My hubby had a burger and he thought it was fine. For 2 of us to eat and have a few beers it was a ridiculously cheap $34 While I can't say we will go back we did not have a bad experience.

- **False Negatives (labeled but missed):** `price` (max_sim=0.407); `staff` (max_sim=0.409)

### T27. `R041` — True: `food quality, price, wait time` | Predicted: `wait time`
> I absolutely love Farren's! I always order the steak salad...every time! I have had many steak salad's at various different restaurants not only in Champaign, but all over the U.S. and nothing even comes close in comparison! This is one great steak salad! I could eat one every day if I could afford it. The service is always fast as well...even during their busy lunch rush! It's a bit on the pricey side, but well worth it! The salad is loaded down with steak. Sirloin, I think. Grilled onions and mushroom, drizzled with a heafty ranch dressing. Not watered down like some places. Finally, it's topped with big chunks of blue cheese! AWESOME!

- **False Negatives (labeled but missed):** `food quality` (max_sim=0.406); `price` (max_sim=0.368)

### T28. `R042` — True: `food quality` | Predicted: `delivery`
> I always walk past this place but never thought of trying it because it looks kinda shady. It is usually pretty empty, lunch or dinner time. So, I have no clue how this place survives. One day, my friend ordered some falafel and grape leaves wrap for takeout just for the heck of it. She was a little unsure if she wanted to try them and I ended up being the scapegoat. The food wasn't fresh and my friend saw the guy reheating the food in a microwave instead of preparing them from scratch. The falafel ended up a little dry and the little leave wraps were sour. I was not sure if it was supposed to taste like that but I found it awful. Maybe I should try the shwarma instead.

- **False Positives (predicted but not labeled):** `delivery` (sim=0.342; trigger: *"One day, my friend ordered some falafel and grape leaves wrap for takeout just for the heck of it."*)
- **False Negatives (labeled but missed):** `food quality` (max_sim=0.327)

### T29. `R044` — True: `food quality` | Predicted: `delivery`
> Ekkk! We went here after reading great reviews and seeing that it was one of The Arizona Republic's top 10 chinese spots in the Valley. Nothing was good, I'm sad to report. The sweet and sour soup had such an odd overly bitter taste, it really wasn't edible. I ordered their version of Happy Family and the "spicy brown sauce" was watery, sweet and made the veggies soggy. My husband ordered the bell pepper chicken, which was just OK. We got our order to go, otherwise I would have sent the soup and my dish back. And maybe would have had a different experience... We've had such a hard time finding a good traditional chinese place in Phoenix.

- **False Positives (predicted but not labeled):** `delivery` (sim=0.368; trigger: *"We got our order to go, otherwise I would have sent the soup and my dish back."*)
- **False Negatives (labeled but missed):** `food quality` (max_sim=0.391)

### T30. `R047` — True: `delivery, food quality, order accuracy, staff` | Predicted: `delivery, staff`
> Best take out Chinese in East Madison. Food is always fresh and well cooked. Sometimes you have to make sure they didn't forget the rice - mainly when the woman who typically works the front counter is not there. I have always found the service to be friendly. Periodically, I have even received free chicken dumplings or a soda. By far the best Moo Shu I have found in Madison after living here for 15 years and trying several of the more upscale places in town. FYI, there is a small seating area here but it is mainly a takeout place.

- **False Negatives (labeled but missed):** `food quality` (max_sim=0.428); `order accuracy` (max_sim=0.281)

### T31. `R048` — True: `food quality, order accuracy` | Predicted: `delivery, order accuracy`
> This Substation II used to be my favorite place to grab a quick bite... but this past year I've been really disappointed. Either my tastes have improved or the quality has gone downhill. The hummus wrap used to be my jam, but lately it's been bland and water-ed down tasting... maybe it's the iceburg lettuce? I do really still like the quality and quantity of the hummus and feta they add, but it seems the other toppings/condiments are lacking in quality. Recently I placed a take out order. Decided to try the 3-cheese veggie sub instead. They totally botched our order. Half of the toppings I asked for weren't there, and things like tomato that I requested be excluded were in abundance... UGH! The quality of the sliced cheeses were yummy, but the wheat roll was dry and overwhelmed all the toppings. What's going on here?

- **False Positives (predicted but not labeled):** `delivery` (sim=0.360; trigger: *"Recently I placed a take out order."*)
- **False Negatives (labeled but missed):** `food quality` (max_sim=0.426)

### T32. `R049` — True: `food quality, staff, wait time` | Predicted: `staff`
> I ordered the Roast Pork loin with Apple raisin dressing, sauerkraut, and German potatoes. Oh yeah... Right Choice! Took a little longer than usual as there was a Large Party of 16 that ordered Just prior to us. Happy to say the waitress took Great care of us, plenty of rolls, drink refills, etc. as we waited. Apple Strudel for the Final Act. So Good, I forgot to take a picture. lol

- **False Negatives (labeled but missed):** `food quality` (max_sim=0.319); `wait time` (max_sim=0.285)

### T33. `R050` — True: `food quality, price, wait time` | Predicted: `price`
> So this isn't the best Mexican food in town by far, but it isn't the worst either. My sister works just down the street from here, so we have met for lunch there a handful of times. The decor is pretty old school and the menu is kinda all over the place with Mexican and American dishes, but they do the stand-bys pretty well. The lunch specials are really the only reason we go back....Two Enchiladas with rice and beans is like $6 on Thursdays...and the service is so fast that if you are in a rush, you can still go to a sit-down place. They have been there forever, so they must be doing something right.

- **False Negatives (labeled but missed):** `food quality` (max_sim=0.426); `wait time` (max_sim=0.345)

### T34. `R051` — True: `cleanliness, price, wait time` | Predicted: `price`
> Occasionally I just feel like going out for just basic breakfast, i come to this particular MacDonald's. It's a place to have a big breakfast and watch some of the interesting people that you now are regulars among others. It's always clean and the service pretty quick. it's by no means and exciting venue! is okay for what it is. I am not a big breakfast eater so it serves the purpose when I am in that particular mood. When I am traveling I often go to a MacDonald's for breakfast. I usually need to eat something and can count on pretty standard fare and a decent price. If it's just before catching a plane in the morning, a Greek meal that I might prefer first thing in the morning might not set well at takeoff as a big breakfast..

- **False Negatives (labeled but missed):** `cleanliness` (max_sim=0.370); `wait time` (max_sim=0.362)

### T35. `R053` — True: `food quality, price` | Predicted: `(none)`
> I have mixed feelings about Ritters. I love it's location and of course the fact it's open 24/7 but you don't quite get what you pay for, compared to other diners. I do however love their pie! I got the strawberry shortcake and it was very large and delicious, definitely recommend.

- **False Negatives (labeled but missed):** `food quality` (max_sim=0.430); `price` (max_sim=0.430)

### T36. `R002` — True: `food quality, price` | Predicted: `food quality`
> I had the pizza special, which is 2 slices and a medium soda for 6 bucks. Overall, the pizza was pretty good. The crust is not your typical crust, it is thick and doughy. But if you like double dough or double crust, then you will like it. The ingredients were fresh and delicious.

- **False Negatives (labeled but missed):** `price` (max_sim=0.311)

### T37. `R005` — True: `staff, wait time` | Predicted: `wait time`
> Terrible wait staff couldn't even seat us. Before we, and another party walked out without even being greeted properly, I observed several employees traipse out the front door, several tables who were waiting for their food for a long time, several employees just standing around out of direct view of the tables, a morbidly obese hostess that could barely physically walk from one end of the store to the other. I think one server was high. Going there was a special request by a 7 year old getting over a long-ish illness, so that makes the shabby treatment more enraging.

- **False Negatives (labeled but missed):** `staff` (max_sim=0.393)

### T38. `R006` — True: `food quality, staff` | Predicted: `staff`
> My husband took me here in our very first date (7years ago) and every year we make a visit. I am absolutely addicted to their crawfish cheesecake and my goodness the crab puffs are amazing. Every visit I contemplate getting a platter of the crab puffs for myself and no one else. The bartenders have always been outstanding with their recommendations and drink specials and extremely friendly when waiting for your table. I love the atmosphere and the waitresses are usually on point and keep our water glasses full which is my biggest pet peeve. Definitely make this a stop if you enjoy and intimate atmosphere with rich food. I am still keeping it 5 stars despite my one issue which is there has rarely (if any) been a menu change in the 7 years of me eating there. Their nightly/weekly specials --when available are delicious, too!

- **False Negatives (labeled but missed):** `food quality` (max_sim=0.383)

### T39. `R010` — True: `food quality` | Predicted: `(none)`
> Sandwich shops are everywhere. So you encounter one that makes their own bread, which you can buy, and the ingredients between the bread are FRESH, you talk about it. Great job!! Had the "greenway", turkey, swiss, lettuce, tomato... Just a simple sandwich that when i bit into, i had to pause to savor the AWSOME FLAVOR OF THE BREAD! Can't eat anything for a while so i can savor the flavor.

- **False Negatives (labeled but missed):** `food quality` (max_sim=0.347)

### T40. `R015` — True: `food quality` | Predicted: `(none)`
> ANOTHER GOOD EATERY FROM THE BIG BURRITO GROUP. We went to celebrate my bros girlfriends b-day. BECAUSE if you sign up for the big burrito birthday club you get a yearly $30 birthday voucher for most of the big burrito restaurants!!! Any who...this place has a high end warm feeling. Menu had alot to choose from in the way of Asian fusion. We tried the calamari which was good. Chopped salad was refreshing but not everyone at the table liked it. I had scallops - large and well cooked. Dessert was show only. The cashew terrine was so so. I would love to try more of the small plates. I felt the entire place was good enough to visit again.

- **False Negatives (labeled but missed):** `food quality` (max_sim=0.422)

### T41. `R017` — True: `food quality` | Predicted: `(none)`
> After eating the burger and fries I quickly decided this place will be a regular for us... Love that it's a dive bar as well .. Warning ! The burgers are very greasy but so worth it ! And the buns are grilled with a little grease too :) I usually don't eat my buns but at this place I did and will. I'm not hungover but this is prob a really good hangover burger too !!

- **False Negatives (labeled but missed):** `food quality` (max_sim=0.369)

### T42. `R018` — True: `food quality` | Predicted: `(none)`
> The ribs were great with mild sauce. The chicken with hot sauce was ok. Hot sauce was nice and hot, but not the greatest flavor. Mild sauce was delicious. Slaw wasn't very good. Mac salad was good. Collard greens... Well, not for me... Definitely worth a visit.

- **False Negatives (labeled but missed):** `food quality` (max_sim=0.355)

### T43. `R021` — True: `food quality` | Predicted: `(none)`
> This place is right around the corner from me and have been here several fans. Anyone who know me, knows I`m a sushi whore so why write about non sushi items you ask? Well I was more impressed with the non sushi items! Don`t get me wrong, sushi is ok here but I have had better elsewhere. What I did enjoy was the trying the Exit Wound bowl. Super spicy crispy shrimp, chicken and veggies was delicious! Maybe being winter, this was a perfect choice for something that warmed me up and boy it sure did! I am curious about the Classified bowl which is rated a 6 fire on the hot scale, and says on the menu: Do Not Order!!) My Exit Wound bowl was rated a 4 fire!

- **False Negatives (labeled but missed):** `food quality` (max_sim=0.385)

### T44. `R024` — True: `cleanliness, food quality, staff, wait time` | Predicted: `cleanliness, food quality, wait time`
> I like the design of this place. It has a huge outdoor patio area, plus balcony, plus indoor seating. We were seated pretty quickly and our server was fairly prompt with our drinks and order even though it was busy. I ordered the Vanna White veggie wrap which is described as grilled veggies and feta cheese in a wrap. Unfortunately there were no grilled veggies in it! It was filled about 85% with lettuce and raw, red onion. The rest was cold black beans, corn, and zucchini and a very light sprinkle of feta. The fries and coleslaw were good. Ketchup and mustard bottles on the table were on their last leg and basically empty. Bathrooms were very dirty with broken soap dispensers, broken door locks and sanitary bins hanging sideways by one last bolt. I want to like this place more, but it felt like no one cared anymore about general upkeep and food quality. Too bad.

- **False Negatives (labeled but missed):** `staff` (max_sim=0.406)

### T45. `R026` — True: `food quality` | Predicted: `(none)`
> The sushi is great but the food on the bar is very average to below in my opinion. We very rarely come but sometimes brave the little food choice for some sushi. Tips:ask Tony at the sushi bar for a crazy roll! If you like egg drop soup you will want to skip it here, it's bland.

- **False Negatives (labeled but missed):** `food quality` (max_sim=0.437)

### T46. `R027` — True: `delivery, food quality` | Predicted: `delivery`
> I was afraid of ordering from this place for no good reason....but now this is our go-to takeout Chinese place when we're feeling lazy. I always order the steamed dumplings (kids love them) and the Delight of Three dish, which is also steamed and very healthy. Their szechuan shrimp dish is tasty as well. Would not recommend the teriyaki chicken app or hot and sour soup. Love that they deliver, and their delivery time is good - not quite the Jimmy John's, where they're ringing the doorbell when you hang up the phone, but still timely!

- **False Negatives (labeled but missed):** `food quality` (max_sim=0.406)

### T47. `R031` — True: `food quality, price` | Predicted: `price`
> So happy that these guys have finally reopened! I went there for dinner a few nights ago and really enjoyed it. I got the Tandoori chicken, which was moist and flavorful. My boyfriend got a mushroom and potato dish which was also excellent. Servings are huge, and prices are low!

- **False Negatives (labeled but missed):** `food quality` (max_sim=0.417)

### T48. `R035` — True: `food quality` | Predicted: `(none)`
> I worked here about three hundred years ago, and I thought it was the greatest bar ever at the time. However, it is not. However, it is still better than just about every other bar on campus, circa 2002. The burgers are phenemonal, as is the BBQ chicken.

- **False Negatives (labeled but missed):** `food quality` (max_sim=0.368)

### T49. `R039` — True: `food quality, staff` | Predicted: `food quality`
> I don't know what it is (certainly not the food) but I love this place! Perhaps it's the individual juke boxes, the pie, the sassy waitresses, the 24 hour availability, or the fact that everything here seems to be a hang over cure but I just can not get enough! I used to live up the street from here and this was definitely my weekend morning hot spot! The food is pretty standard diner food. I've never come here late at night (and probably wouldn't want to) but in the mornings Ritter's is definitely a fantastic spot.

- **False Negatives (labeled but missed):** `staff` (max_sim=0.442)

### T50. `R045` — True: `food quality` | Predicted: `(none)`
> Great food... Can not even explain the enjoyment from the Greek pizza! So delicious in my mouth! And the Guiness promo! The boyfriend got free glasses! AND for the desert... Berry cobbler... YUM! Just moved from beach area CA... So not biased! Please enjoy this place?

- **False Negatives (labeled but missed):** `food quality` (max_sim=0.356)

### T51. `R046` — True: `food quality, staff` | Predicted: `staff`
> The food was okay but some of the staff are very rude and uncourteous. I had a very unpleasant encounter during lunch time once when the person serving the food demanded a better tip from me when I was leaving the restaurant!!! I had actually tipped him fairly well and I think it is very unprofessional to vocally demand for more money even otherwise! He did not seem to care that I was a regular at the restaurant before this incident and I have decided never to visit the place again.

- **False Negatives (labeled but missed):** `food quality` (max_sim=0.358)

### T52. `R058` — True: `food quality` | Predicted: `(none)`
> This is so not in my ballpark. My family used to torture me and take me to Souper Salad when it was at the Pavillions. I was dragged here by some folks when attending a seminar nearby. For what it is, it wasn't bad. Veggies & salads seemed to be quite fresh. Pretty tasty. They had a huge selection of soups which is always good. I think there about 8 options and I hit on 2 of them. Thank goodness they had the baked potato bar. Pretty hard to mess that up. Pizzas (which I find to usually be terrible at these places) wasn't bad. Kind of a meager selection at the pasta bar. I always dig the frozen yogurt bar. Butterscotch ftw. Walking in & out though, the sight of St. Francis and the proximity to Postino were killing me. While I will never go to one of these places on my own volition, I can handle Sweet Tomatoes and am confident that I'll be able to rustle up something acceptable.

- **False Negatives (labeled but missed):** `food quality` (max_sim=0.382)

### T53. `R059` — True: `food quality, price, staff` | Predicted: `food quality, price`
> I was hesitant on trying Juan's, as I fellow Yelper who I respect, totally slammed this place, several years ago. Well, I am glad I did give this place a chance. For what it is (cheap Mexican food place) it is very good. I did not love the chips and salsa (free) but the food was fresh and tasty. Refried Beans, great, rice was so, so. Their taco's reminded us of a famous taco place in California (Tito's) they do serve beer and wine (wine is super cheap at $2.50 per glass) our server was really nice.

- **False Negatives (labeled but missed):** `staff` (max_sim=0.332)

### T54. `R060` — True: `staff` | Predicted: `food quality, staff`
> Best chef, wait staff and ambience in town, topped off by a menu with ample flexibility.

- **False Positives (predicted but not labeled):** `food quality` (sim=0.497; trigger: *"Best chef, wait staff and ambience in town, topped off by a menu with ample flexibility."*)

---

## Failure cases

1. **Case 1**
   - **Review ID:**
   - **What went wrong:**
   - **Why it failed:**

2. **Case 2**
   - **Review ID:**
   - **What went wrong:**
   - **Why it failed:**

3. **Case 3**
   - **Review ID:**
   - **What went wrong:**
   - **Why it failed:**

4. **Case 4**
   - **Review ID:**
   - **What went wrong:**
   - **Why it failed:**

5. **Case 5**
   - **Review ID:**
   - **What went wrong:**
   - **Why it failed:**
